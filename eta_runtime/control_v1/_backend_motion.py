"""Motion scheduling, waypoint execution, and safety guards for the control backend."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import stat
import threading
import zipfile
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .control_math import orientation_error_world, quat_wxyz_to_rot, rot_to_quat_wxyz
from .robosuite_env import GRIPPER_MAX_WIDTH_M, GRIPPER_MIN_WIDTH_M
from .sandbox import CustomAction, CustomControllerError
from .schemas import (
    MAX_Q_WAYPOINTS,
    MAX_SEGMENT_DURATION_S,
    MAX_TICK_TRAJ_ROWS,
    DualArmGoal,
    ExecuteInput,
    PoseTarget,
    StopConditions,
    _DUAL_MOTION_FIELDS,
)
from .verifier import GUARD_DAMPING_MODE
from .wipe_env import CONTROL_DT


_SIDES = ("left", "right")
PROBE_FORCE_GUARD_FRACTION = 0.8
PROBE_MAX_VEL_MPS = 0.05
WAYPOINT_RAMP_FRACTION = 0.85
JOINT_TARGET_RAMP_FRACTION = 0.8
MIN_FORCE_CONTACT_BASE_N = 2.5
MIN_FORCE_CONTACT_MARGIN_N = 0.5
MAX_FORCE_RETREAT_GRACE_STEPS = 8
DIRECT_TORQUE_BRAKE_STEPS = 6
GRIPPER_FORCE_GUARD_SPIKE_MULT = 1.30
GRIPPER_FORCE_GUARD_STREAK = 2
IK_FAILURE_GUARD_STREAK = 5
FORCE_GUARD_RETREAT_GRACE_FRACTION = 0.8
FORCE_GUARD_RETREAT_GRACE_STEPS = 8
_Segment = tuple[dict[str, Any], int, np.ndarray | None, np.ndarray | None, dict[str, dict[str, Any]] | None]
_RESERVED_CUSTOM_GOAL_KEYS = frozenset((
    *_DUAL_MOTION_FIELDS, "arm", "_dual_ee_arm", "_probe_max_vel_mps", "pos", "quat_wxyz", "euler_xyz",
    "pose_target", "ee_pose", "q_target", "q_waypoints", "left_pos", "right_pos",
    "left_quat_wxyz", "right_quat_wxyz", "gripper_only", "dual_gripper_only", "hold", "hold_q",
    "gripper_cmd", "gripper_width_m", "gripper_left_m", "gripper_right_m", "left_gripper", "right_gripper",
))


@contextmanager
def _open_workspace_directory(root: Path, parts: tuple[str, ...] = ()):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in parts:
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        yield fd
    finally:
        os.close(fd)


def _read_workspace_file(root: Path, path: Path, limit: int) -> bytes:
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError("expected a workspace-relative file path")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with _open_workspace_directory(root, path.parts[:-1]) as fd:
        with os.fdopen(os.open(path.name, flags, dir_fd=fd), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("expected a regular file")
            data = stream.read(limit + 1) if info.st_size <= limit else b""
    if info.st_size > limit or len(data) > limit:
        raise ValueError(f"file exceeds {limit // 1024} KiB ({limit} bytes)")
    return data


def _read_npy_header(stream: BytesIO) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read an NPY v1.0/v2.0/v3.0 header via public ``numpy.lib.format`` APIs (NumPy 1.x + 2.x)."""
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version in ((2, 0), (3, 0)):
        return np.lib.format.read_array_header_2_0(stream)
    raise ValueError(f"unsupported NPY format version {version!r}")


_NPZ_ALLOWED_KEYS = frozenset((
    "q", "ee_pos", "ee_quat_wxyz", "dt_s", "timestamps_s", "gripper", "gripper_left", "gripper_right",
))
_NPZ_MAX_BYTES = 2 * 1024 * 1024
_NPZ_MAX_UNCOMPRESSED_BYTES = 4 * 1024 * 1024


class _TickTrajectory(NamedTuple):
    q: np.ndarray | None = None
    dt_s: float | None = None
    timestamps_s: np.ndarray | None = None
    gripper: np.ndarray | None = None
    gripper_left: np.ndarray | None = None
    gripper_right: np.ndarray | None = None
    ee_pos: np.ndarray | None = None
    ee_quat_wxyz: np.ndarray | None = None


def _tick_traj_len(traj: _TickTrajectory) -> int:
    if traj.q is not None:
        return len(traj.q)
    if traj.ee_pos is not None:
        return len(traj.ee_pos)
    return 0


def _validate_untimed_npz_velocity(
    tick_traj: _TickTrajectory, q_start: np.ndarray, step_dt: float
) -> None:
    """Fail fast on untimed sparse .npz trajectories that would whip the arm at 1 row/tick."""
    if tick_traj.dt_s is not None or tick_traj.timestamps_s is not None or tick_traj.q is None or len(tick_traj.q) == 0:
        return
    q_arr = tick_traj.q
    q0 = np.asarray(q_start, dtype=np.float64).reshape(-1)
    seq = np.vstack([q0.reshape(1, -1), q_arr]) if q0.size == q_arr.shape[1] else q_arr
    if len(seq) < 2:
        return
    max_step_rad = float(np.max(np.abs(np.diff(seq, axis=0))))
    implied_vel = max_step_rad / step_dt
    if implied_vel > 5.0 + 1e-3:
        raise ValueError(
            f"untimed .npz trajectory ({len(q_arr)} rows, no dt_s/timestamps_s) "
            f"runs at 1 row/tick (dt={step_dt:g}s, capped by duration_s) and implies "
            f"{implied_vel:.1f} rad/s (> 5 rad/s; max step {max_step_rad:.3f} rad/row); "
            "save sparse waypoints as .npy for duration_s interpolation or include explicit "
            "dt_s or timestamps_s in .npz"
        )


def _validate_untimed_cartesian_npz_velocity(
    tick_traj: _TickTrajectory, ee_start: np.ndarray, step_dt: float
) -> None:
    """Fail fast on untimed sparse Cartesian .npz trajectories that imply extreme EE speed."""
    if tick_traj.dt_s is not None or tick_traj.timestamps_s is not None or tick_traj.ee_pos is None or len(tick_traj.ee_pos) == 0:
        return
    p_arr = tick_traj.ee_pos
    p0 = np.asarray(ee_start, dtype=np.float64).reshape(-1)
    seq = np.vstack([p0.reshape(1, 3), p_arr]) if p0.size == 3 else p_arr
    if len(seq) < 2:
        return
    max_step_m = float(np.max(np.linalg.norm(np.diff(seq, axis=0), axis=1)))
    implied_vel = max_step_m / step_dt
    if implied_vel > 3.0 + 1e-3:
        raise ValueError(
            f"untimed Cartesian .npz trajectory ({len(p_arr)} rows, no dt_s/timestamps_s) "
            f"runs at 1 row/tick (dt={step_dt:g}s) and implies {implied_vel:.2f} m/s (> 3.0 m/s; "
            f"max step {max_step_m:.4f} m/row); include explicit dt_s or timestamps_s in .npz"
        )


def _tick_traj_natural_steps(traj: _TickTrajectory, step_dt: float) -> int:
    n = _tick_traj_len(traj)
    if traj.timestamps_s is not None:
        span = max(0.0, float(traj.timestamps_s[-1] - traj.timestamps_s[0]))
        return max(1, int(math.ceil(max(0.0, span / step_dt - 1e-6))) + 1)
    if traj.dt_s is not None:
        if abs(traj.dt_s - step_dt) <= 1e-9:
            return max(1, n)
        span = max(0, n - 1) * traj.dt_s
        return max(1, int(math.ceil(max(0.0, span / step_dt - 1e-6))) + 1)
    return max(1, n)


def _tick_traj_interp_indices(
    traj: _TickTrajectory, local_step: int, step_dt: float
) -> tuple[int, int, float]:
    n = _tick_traj_len(traj)
    if n <= 1:
        return 0, 0, 0.0
    if traj.timestamps_s is not None:
        ts = traj.timestamps_s
        t = float(ts[0]) + local_step * step_dt
        if t >= float(ts[-1]):
            return n - 1, n - 1, 0.0
        if t <= float(ts[0]):
            return 0, 0, 0.0
        hi = min(max(int(np.searchsorted(ts, t, side="right")), 1), n - 1)
        lo = hi - 1
        denom = float(ts[hi] - ts[lo])
        return lo, hi, ((t - float(ts[lo])) / denom if denom > 1e-12 else 0.0)
    if traj.dt_s is not None and abs(traj.dt_s - step_dt) > 1e-9:
        pos = (local_step * step_dt) / traj.dt_s
        if pos <= 0.0:
            return 0, 0, 0.0
        if pos >= n - 1:
            return n - 1, n - 1, 0.0
        lo = int(math.floor(pos))
        return lo, min(n - 1, lo + 1), pos - lo
    idx = min(n - 1, local_step)
    return idx, idx, 0.0


def _slerp_quat_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64).reshape(4)
    b = np.asarray(q1, dtype=np.float64).reshape(4)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = (1.0 - alpha) * a + alpha * b
    else:
        theta = math.acos(min(1.0, max(-1.0, dot)))
        sin_t = math.sin(theta)
        out = (math.sin((1.0 - alpha) * theta) * a + math.sin(alpha * theta) * b) / sin_t
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _sample_tick_grippers(
    traj: _TickTrajectory, idx0: int, idx1: int, alpha: float
) -> tuple[float | None, float | None, float | None]:
    def _samp_1d(arr: np.ndarray | None) -> float | None:
        if arr is None:
            return None
        if idx0 == idx1:
            return float(arr[idx0])
        return float((1.0 - alpha) * arr[idx0] + alpha * arr[idx1])

    return _samp_1d(traj.gripper), _samp_1d(traj.gripper_left), _samp_1d(traj.gripper_right)


def _sample_tick_trajectory(
    traj: _TickTrajectory, local_step: int, step_dt: float
) -> tuple[np.ndarray, float | None, float | None, float | None]:
    assert traj.q is not None
    idx0, idx1, alpha = _tick_traj_interp_indices(traj, local_step, step_dt)
    q_ref = traj.q[idx0] if idx0 == idx1 else ((1.0 - alpha) * traj.q[idx0] + alpha * traj.q[idx1])
    g, gl, gr = _sample_tick_grippers(traj, idx0, idx1, alpha)
    return q_ref, g, gl, gr


def _sample_cartesian_tick_trajectory(
    traj: _TickTrajectory, local_step: int, step_dt: float
) -> tuple[np.ndarray, np.ndarray | None, float | None, float | None, float | None]:
    assert traj.ee_pos is not None
    idx0, idx1, alpha = _tick_traj_interp_indices(traj, local_step, step_dt)
    pos_ref = traj.ee_pos[idx0] if idx0 == idx1 else ((1.0 - alpha) * traj.ee_pos[idx0] + alpha * traj.ee_pos[idx1])
    quat_ref: np.ndarray | None = None
    if traj.ee_quat_wxyz is not None:
        quat_ref = (
            traj.ee_quat_wxyz[idx0]
            if idx0 == idx1
            else _slerp_quat_wxyz(traj.ee_quat_wxyz[idx0], traj.ee_quat_wxyz[idx1], alpha)
        )
    g, gl, gr = _sample_tick_grippers(traj, idx0, idx1, alpha)
    return pos_ref, quat_ref, g, gl, gr


def _check_waypoint_shape(shape: tuple[int, ...], *, max_rows: int = MAX_Q_WAYPOINTS) -> None:
    if len(shape) == 2 and shape[0] > max_rows:
        hint = "; subsample in Python before calling execute" if max_rows == MAX_Q_WAYPOINTS else ""
        raise ValueError(
            f"q_waypoints_path has {shape[0]} rows > max {max_rows}{hint}"
        )
    if len(shape) != 2 or not (1 <= shape[0] and 1 <= shape[1] <= 32):
        raise ValueError(f"q_waypoints_path requires a 2D array with 1..{max_rows} rows and 1..32 columns")


def _load_bounded_npy_bytes(
    raw: bytes, *, max_bytes: int, check_shape: Any | None = None
) -> np.ndarray:
    """Validate an NPY header + exact byte length before allocating via ``np.load``."""
    if len(raw) > max_bytes:
        raise ValueError(f"NPY payload {len(raw)} bytes exceeds limit {max_bytes}")
    stream = BytesIO(raw)
    shape, _, dtype = _read_npy_header(stream)
    if dtype.kind not in "iuf":
        raise ValueError("expected primitive real numeric dtype")
    if check_shape is not None:
        check_shape(shape)
    if len(raw) - stream.tell() != math.prod(shape) * dtype.itemsize:
        raise ValueError("NPY byte size does not match its header")
    stream.seek(0)
    return np.load(stream, allow_pickle=False)


def _load_npz_trajectory(data: bytes) -> tuple[np.ndarray, _TickTrajectory]:
    with zipfile.ZipFile(BytesIO(data), "r") as zf:
        infos = zf.infolist()
        if len(infos) > len(_NPZ_ALLOWED_KEYS):
            raise ValueError(f".npz archive has {len(infos)} entries > max {len(_NPZ_ALLOWED_KEYS)}")
        total_uncompressed = sum(int(info.file_size) for info in infos)
        if total_uncompressed > _NPZ_MAX_UNCOMPRESSED_BYTES:
            raise ValueError(
                f".npz uncompressed payload {total_uncompressed} bytes exceeds limit {_NPZ_MAX_UNCOMPRESSED_BYTES}"
            )
        members: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            if not info.filename.endswith(".npy"):
                raise ValueError(f"unsupported .npz entry {info.filename!r}; expected .npy arrays")
            key = info.filename[:-4]
            if key in members:
                raise ValueError(f"duplicate .npz key {key!r}")
            members[key] = info
        keys = set(members)
        unknown = keys - _NPZ_ALLOWED_KEYS
        if unknown:
            raise ValueError(f"unsupported .npz key(s) {sorted(unknown)}; allowed={sorted(_NPZ_ALLOWED_KEYS)}")
        if "q" in keys and "ee_pos" in keys:
            raise ValueError(".npz trajectory cannot specify both 'q' and 'ee_pos'")
        if "q" not in keys and "ee_pos" not in keys:
            raise ValueError(".npz trajectory requires a 2D 'q' or 'ee_pos' array")
        if "ee_quat_wxyz" in keys and "ee_pos" not in keys:
            raise ValueError(".npz trajectory 'ee_quat_wxyz' requires 'ee_pos'")

        def _read_member(k: str, check_shape: Any | None = None) -> np.ndarray:
            info = members[k]
            if info.file_size > _NPZ_MAX_UNCOMPRESSED_BYTES:
                raise ValueError(f".npz entry {k!r} exceeds uncompressed byte limit")
            with zf.open(info, "r") as fp:
                raw = fp.read(_NPZ_MAX_UNCOMPRESSED_BYTES + 1)
            return _load_bounded_npy_bytes(raw, max_bytes=_NPZ_MAX_UNCOMPRESSED_BYTES, check_shape=check_shape)

        q: np.ndarray | None = None
        ee_pos: np.ndarray | None = None
        ee_quat_wxyz: np.ndarray | None = None
        if "q" in keys:
            q_raw = _read_member("q", lambda s: _check_waypoint_shape(s, max_rows=MAX_TICK_TRAJ_ROWS))
            with np.errstate(over="ignore"):
                q = q_raw.astype(np.float64, copy=True)
            if not np.isfinite(q).all():
                raise ValueError("expected finite joint angles in 'q'")
            n_rows = int(q.shape[0])
            primary_arr = q
        else:
            def _check_ee_pos_shape(s: tuple[int, ...]) -> None:
                if len(s) != 2 or not (1 <= s[0] <= MAX_TICK_TRAJ_ROWS) or s[1] != 3:
                    raise ValueError(f".npz 'ee_pos' requires shape [1..{MAX_TICK_TRAJ_ROWS}, 3], got {s}")

            p_raw = _read_member("ee_pos", _check_ee_pos_shape)
            with np.errstate(over="ignore"):
                ee_pos = p_raw.astype(np.float64, copy=True)
            if not np.isfinite(ee_pos).all():
                raise ValueError("expected finite world positions in 'ee_pos'")
            n_rows = int(ee_pos.shape[0])
            primary_arr = ee_pos
            if "ee_quat_wxyz" in keys:
                def _check_quat_shape(s: tuple[int, ...]) -> None:
                    if len(s) != 2 or s != (n_rows, 4):
                        raise ValueError(f".npz 'ee_quat_wxyz' requires shape ({n_rows}, 4), got {s}")

                quat_raw = _read_member("ee_quat_wxyz", _check_quat_shape)
                with np.errstate(over="ignore"):
                    quat_arr = quat_raw.astype(np.float64, copy=True)
                if not np.isfinite(quat_arr).all():
                    raise ValueError("expected finite quaternions in 'ee_quat_wxyz'")
                norms = np.linalg.norm(quat_arr, axis=1)
                if bool(np.any((norms < 0.95) | (norms > 1.05))):
                    raise ValueError(".npz 'ee_quat_wxyz' rows must be unit quaternions (norm in [0.95, 1.05])")
                ee_quat_wxyz = quat_arr / norms[:, None]

        dt_s: float | None = None
        timestamps_s: np.ndarray | None = None
        if "dt_s" in keys and "timestamps_s" in keys:
            raise ValueError("specify at most one of 'dt_s' or 'timestamps_s' in .npz trajectory")
        if "dt_s" in keys:
            raw_dt = _read_member("dt_s")
            if raw_dt.size != 1:
                raise ValueError("'dt_s' must be a single real number")
            dt_val = float(raw_dt.reshape(-1)[0])
            if not math.isfinite(dt_val) or dt_val <= 0.0 or dt_val > MAX_SEGMENT_DURATION_S:
                raise ValueError(f"'dt_s' must be in (0, {MAX_SEGMENT_DURATION_S}] s")
            if max(0, n_rows - 1) * dt_val > MAX_SEGMENT_DURATION_S + 1e-6:
                raise ValueError(f".npz trajectory duration exceeds max {MAX_SEGMENT_DURATION_S} s")
            dt_s = dt_val
        if "timestamps_s" in keys:
            raw_ts = _read_member("timestamps_s")
            if raw_ts.ndim != 1 or raw_ts.shape[0] != n_rows:
                raise ValueError(f"'timestamps_s' must be a 1D real array of length {n_rows}")
            ts = raw_ts.astype(np.float64, copy=True)
            if not np.isfinite(ts).all() or float(ts[0]) < 0.0 or (n_rows > 1 and bool(np.any(np.diff(ts) < 0.0))):
                raise ValueError("'timestamps_s' must be finite, non-negative, and non-decreasing")
            if float(ts[-1] - ts[0]) > MAX_SEGMENT_DURATION_S + 1e-6:
                raise ValueError(f".npz 'timestamps_s' span exceeds max {MAX_SEGMENT_DURATION_S} s")
            timestamps_s = ts

        if "gripper" in keys and ("gripper_left" in keys or "gripper_right" in keys):
            raise ValueError("cannot combine 'gripper' with 'gripper_left'/'gripper_right' in .npz trajectory")

        def _load_grip(k: str) -> np.ndarray | None:
            if k not in keys:
                return None
            raw_g = _read_member(k)
            if raw_g.ndim != 1 or raw_g.shape[0] != n_rows:
                raise ValueError(f"{k!r} must be a 1D real array of length {n_rows}")
            arr = raw_g.astype(np.float64, copy=True)
            if not np.isfinite(arr).all() or bool(np.any((arr < 0.0) | (arr > 0.15))):
                raise ValueError(f"{k!r} widths must be finite and in [0.0, 0.15] m")
            return arr

        traj = _TickTrajectory(
            q=q,
            dt_s=dt_s,
            timestamps_s=timestamps_s,
            gripper=_load_grip("gripper"),
            gripper_left=_load_grip("gripper_left"),
            gripper_right=_load_grip("gripper_right"),
            ee_pos=ee_pos,
            ee_quat_wxyz=ee_quat_wxyz,
        )
    return primary_arr, traj


def _load_waypoints(
    root: Path, path: str, *, max_rows: int = MAX_Q_WAYPOINTS,
) -> tuple[list[list[float]], dict[str, Any]]:
    relative = Path(path)
    if relative.suffix not in (".json", ".npy", ".npz"):
        raise ValueError("q_waypoints_path must be a workspace-relative .npz, .npy, or .json file")
    limit = 131072 if relative.suffix == ".json" else _NPZ_MAX_BYTES
    try:
        data = _read_workspace_file(root, relative, limit)
    except (OSError, ValueError) as exc:
        raise ValueError(f"q_waypoints_path could not read regular file without symlinks: {exc}") from exc
    tick_traj: _TickTrajectory | None = None
    try:
        if relative.suffix == ".npz":
            array, tick_traj = _load_npz_trajectory(data)
            shape = array.shape
        elif relative.suffix == ".npy":
            array = _load_bounded_npy_bytes(
                data, max_bytes=limit, check_shape=lambda s: _check_waypoint_shape(s, max_rows=MAX_TICK_TRAJ_ROWS),
            )
            shape = array.shape
        else:
            rows = json.loads(data)
            if not isinstance(rows, list) or not rows or not isinstance(rows[0], list):
                raise ValueError("expected a 2D array of real numbers")
            shape = len(rows), len(rows[0])
            _check_waypoint_shape(shape, max_rows=max_rows)
            if any(not isinstance(row, list) or len(row) != shape[1] for row in rows):
                raise ValueError("expected a rectangular array")
            if any(type(value) not in (int, float) for row in rows for value in row):
                raise ValueError("expected real numbers (booleans are invalid)")
            array = np.asarray(rows, dtype=np.float64)
        with np.errstate(over="ignore"):
            array = array.astype(np.float64, copy=False)
        if not np.isfinite(array).all():
            raise ValueError("expected finite joint angles")
    except (ValueError, OverflowError, RecursionError, OSError, zipfile.BadZipFile) as exc:
        if str(exc).startswith("q_waypoints_path"):
            raise
        raise ValueError(f"invalid q_waypoints_path: {exc}") from exc
    meta: dict[str, Any] = {"sha256": hashlib.sha256(data).hexdigest(), "shape": list(shape)}
    if tick_traj is not None:
        meta["tick_native"] = True
        meta["_tick_trajectory"] = tick_traj
    return array.tolist(), meta


class _MotionPlan(NamedTuple):
    segments: list[_Segment]
    mode: str
    ee_arm: str | None
    dual_targets: dict[str, dict[str, Any]]
    floor_steps: int
    gripper_width_m: float | None
    step_dt: float
    stop_conditions: StopConditions | None
    tick_traj: tuple[str, _TickTrajectory] | None = None
    typed_gripper: dict[str, Any] = {}


class _MotionResult(NamedTuple):
    steps: int
    waypoints: int
    stop_trigger: str
    guard_events: list[str]
    error: str | None
    ik: dict[str, dict[str, Any]] | None
    pos: np.ndarray | None
    rotation: np.ndarray | None
    q: np.ndarray | None
    query_arm: str | None
    ee_pose: Any
    ee_pose_takes_arm: bool
    tolerance_checked: list[str] | None = None
    policy_info: dict[str, Any] | None = None


def _side_q(q: np.ndarray, side: str, size: int) -> np.ndarray:
    if side == "left":
        return q[:size]
    half = q.size // 2
    return q[half : half + size] if q.size >= half + size else q[-size:]


def _wxyz(xyzw: np.ndarray) -> list[float]:
    return [float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2])]


def _pose_rotation(pose: PoseTarget) -> np.ndarray | None:
    if pose.quat_wxyz is not None:
        return quat_wxyz_to_rot(np.asarray(pose.quat_wxyz, dtype=np.float64))
    if pose.euler_xyz is not None:
        return Rotation.from_euler("xyz", pose.euler_xyz).as_matrix()
    return None


class _BackendMotion:
    def _supports_ee_pose_targets(self) -> bool:
        if self._supports_direct_torque:
            return True
        has_method = any(
            hasattr(self.env, fn) for fn in ("step_ee_pose", "step_arm_pose", "step_dual_pose")
        )
        if not has_method:
            return False
        modes = getattr(self.env, "supported_control_modes", None)
        if modes:
            return any(("ee" in str(m).lower() or "pose" in str(m).lower()) for m in modes)
        return True

    def _supports_joint_targets(self) -> bool:
        if self._supports_direct_torque:
            return True
        has_method = any(
            hasattr(self.env, fn)
            for fn in ("step_joint_targets", "step_joint_pos", "step_joint_target")
        )
        if not has_method:
            return False
        modes = getattr(self.env, "supported_control_modes", None)
        if modes:
            return any("joint" in str(m).lower() for m in modes)
        return True

    def _record_fatal_env_error(self, exc: BaseException) -> None:
        if isinstance(exc, ValueError):
            return
        if not self._checker_error:
            self._checker_error = f"env_rpc_failed:{type(exc).__name__}:{exc}"

    def _current_checker_error(self) -> str | None:
        env_err = getattr(self.env, "checker_error", None)
        if callable(env_err):
            try:
                env_err = env_err()
            except Exception:
                env_err = None
        err = self._checker_error or (str(env_err) if env_err else None)
        return str(err).strip() or None if err else None

    def _step_torque_record(
        self,
        torque: np.ndarray,
        *,
        gripper_width_m: float | None = None,
    ) -> dict[str, Any]:
        try:
            if gripper_width_m is not None:
                step_fn = self.env.step_torque
                if "gripper_width_m" in inspect.signature(step_fn).parameters:
                    raw_record = step_fn(torque, gripper_width_m=gripper_width_m)
                else:
                    if hasattr(self.env, "set_gripper_width"):
                        self.env.set_gripper_width(gripper_width_m)
                    raw_record = step_fn(torque)
            else:
                raw_record = self.env.step_torque(torque)
        except BaseException as exc:
            self._record_fatal_env_error(exc)
            raise
        return self._normalize_step_record(raw_record)

    def _build_custom_kinematic_goal(
        self, action: CustomAction
    ) -> tuple[dict[str, Any], bool, float | None]:
        """Convert a joint-target ``CustomAction`` into a ``_step_kinematic`` goal dict."""
        applied: dict[str, Any] = {}
        has_arm = False
        if action.q_target is not None:
            applied["q_target"] = action.q_target
            has_arm = True
        if action.q_left is not None:
            applied["left_q_target"] = action.q_left
            has_arm = True
        if action.q_right is not None:
            applied["right_q_target"] = action.q_right
            has_arm = True
        if action.left_pos is not None:
            applied["left_pos"] = action.left_pos
            has_arm = True
        if action.left_quat_wxyz is not None:
            applied["left_quat_wxyz"] = action.left_quat_wxyz
        if action.right_pos is not None:
            applied["right_pos"] = action.right_pos
            has_arm = True
        if action.right_quat_wxyz is not None:
            applied["right_quat_wxyz"] = action.right_quat_wxyz

        is_dual = bool(getattr(self.env, "dual_arm", False))
        any_grip = (
            action.gripper is not None
            or action.gripper_left is not None
            or action.gripper_right is not None
        )
        if any_grip and not getattr(self.env, "has_gripper", False):
            raise CustomControllerError("gripper command is not supported on this robot", kind="model")
        if action.gripper is not None:
            gw = self._resolve_gripper_width_m(action.gripper)
            if is_dual:
                applied["gripper_left_m"] = gw
                applied["gripper_right_m"] = gw
            else:
                applied["gripper_cmd"] = action.gripper
                applied["gripper_width_m"] = gw
        if action.gripper_left is not None:
            applied["gripper_left_m"] = self._resolve_gripper_width_m(action.gripper_left)
        if action.gripper_right is not None:
            applied["gripper_right_m"] = self._resolve_gripper_width_m(action.gripper_right)
        for drive_key in (
            "left_arm_drive",
            "right_arm_drive",
            "left_gripper_drive",
            "right_gripper_drive",
            "gripper_slew_step",
        ):
            drive_val = getattr(action, drive_key, None)
            if drive_val is not None:
                applied[drive_key] = drive_val

        has_grip = any(k in applied for k in ("gripper_width_m", "gripper_left_m", "gripper_right_m"))
        step_is_gripper_only = (not has_arm) and has_grip
        if step_is_gripper_only:
            applied["dual_gripper_only" if is_dual else "gripper_only"] = True
        return applied, step_is_gripper_only, applied.get("gripper_width_m")

    def _damping_halt(
        self,
        steps: int = 8,
        *,
        seg_buffers: dict[str, list[Any]] | None = None,
    ) -> int:
        """Arrest motion with inertia-scaled velocity damping and gravity compensation."""
        if not self._supports_direct_torque:
            return 0
        executed = 0
        max_t = (
            getattr(getattr(self.env, "scene", None), "max_episode_time_s", None)
            if getattr(self, "_enforce_sim_time_limit", True)
            else None
        )
        for _ in range(steps):
            if max_t is not None and float(getattr(self.env, "sim_time_s", 0.0)) + self._control_dt > float(max_t) + 1e-9:
                break
            data = getattr(self.env, "data", None)
            qvel_idx = getattr(self.env, "joint_qvel_idx", None)
            if data is not None and qvel_idx is not None and hasattr(data, "qvel"):
                dq = data.qvel[qvel_idx]
            else:
                dq = np.asarray(self.env.read_state().get("dq", np.zeros(self._arm_dof)), dtype=np.float64)
            # Remove 80% of joint velocity per held tick in free dynamics, before actuator clipping.
            tau_stop = self.env.gravity_coriolis() - (0.8 / self._control_dt) * (self.env.mass_matrix() @ dq)
            rec = self._step_torque_record(tau_stop)
            self._record_step_trace(
                rec,
                mode=GUARD_DAMPING_MODE,
                tgt_pos=None,
                seg_buffers=seg_buffers,
            )
            executed += 1
        return executed

    def _q_waypoints_floor_steps(
        self,
        *,
        q_start: np.ndarray,
        waypoints: list[list[float]] | np.ndarray,
        step_dt: float,
    ) -> int:
        min_dur_s = self._joint_waypoints_min_duration_s(q_start, waypoints)
        if min_dur_s <= 0.0:
            return 0
        if getattr(self, "_enforce_sim_time_limit", True):
            rem_ep_s = max(0.0, float(self.env.scene.max_episode_time_s) - float(self.env.sim_time_s))
            eff_floor_s = min(8.0, rem_ep_s, min_dur_s)
        else:
            eff_floor_s = min(8.0, min_dur_s)
        if eff_floor_s <= 0.0:
            return 0
        max_cap_steps = max(1, int(round(8.0 / step_dt)))
        return min(max_cap_steps, max(1, int(math.ceil(eff_floor_s / step_dt))))

    @staticmethod
    def _joint_waypoints_min_duration_s(
        q_start: np.ndarray,
        waypoints: list[list[float]] | np.ndarray,
    ) -> float:
        """Compute physical joint travel duration floor for ordered joint waypoints (P1-7)."""
        knots = [np.asarray(q_start, dtype=np.float64).reshape(-1)] + [
            np.asarray(wp, dtype=np.float64).reshape(-1) for wp in waypoints
        ]
        path_linf = sum(
            float(np.max(np.abs(knots[i + 1] - knots[i])))
            for i in range(len(knots) - 1)
            if knots[i].size > 0 and knots[i + 1].size == knots[i].size
        )
        if path_linf < 0.8:
            return 0.0
        return min(8.0, path_linf / 1.6 + 0.30)

    @staticmethod
    def _gripper_opening_complete(goal: dict[str, Any], rec: dict[str, Any], gripper_width_m: float | None) -> bool:
        arms = rec.get("arms")
        widths = (
            ((goal.get(f"gripper_{side}_m"), (arms.get(side) or {}).get("gripper_width_m")) for side in _SIDES)
            if isinstance(arms, dict) and any(goal.get(f"gripper_{side}_m") is not None for side in _SIDES)
            else ((gripper_width_m, rec.get("gripper_width_m")),)
        )
        return not any(
            target is not None and width is not None and math.isfinite(float(width))
            and float(target) > float(width) + 0.004
            for target, width in widths
        )

    @staticmethod
    def _interp_knots_by_travel(knots: np.ndarray, travel: np.ndarray, cumulative: np.ndarray, frac: float) -> np.ndarray:
        if frac >= 1.0:
            return knots[-1]
        distance = frac * cumulative[-1]
        leg = min(int(np.searchsorted(cumulative, distance, side="right")) - 1, len(travel) - 1)
        weight = (distance - cumulative[leg]) / travel[leg] if travel[leg] else 0.0
        return (1.0 - weight) * knots[leg] + weight * knots[leg + 1]

    def _current_q(self) -> np.ndarray:
        """Read current arm joint vector across both MuJoCo and proxy/kinematic adapters."""
        data = getattr(self.env, "data", None)
        qpos_idx = getattr(self.env, "joint_qpos_idx", None)
        if data is not None and qpos_idx is not None and hasattr(data, "qpos"):
            return np.asarray(data.qpos[qpos_idx], dtype=np.float64).copy()
        state = self.env.read_state()
        if "q" in state:
            return np.asarray(state["q"], dtype=np.float64).reshape(-1)
        if "arms" in state and isinstance(state["arms"], dict):
            arms = state["arms"]
            parts = [
                np.asarray(arms[k]["q"], dtype=np.float64).reshape(-1)
                for k in ("left", "right")
                if k in arms and "q" in arms[k]
            ]
            if parts:
                return np.concatenate(parts)
        return np.zeros(self._arm_dof, dtype=np.float64)

    def _clear_nonft_grace(self, side: str | None = None) -> None:
        if side is None:
            self._nonft_guard_state.clear()
            self._nonft_retract_state.clear()
        else:
            self._nonft_guard_state.pop(side, None)
            self._nonft_retract_state.pop(side, None)

    def _slice_arm_q(self, q_full: Any, arm_key: str) -> tuple[float, ...] | None:
        """Extract joint vector tuple for arm_key ('__single__', 'left', or 'right')."""
        q_arr = [float(v) for v in np.asarray(q_full, dtype=np.float64).reshape(-1)]
        if not q_arr:
            return None
        if arm_key == "__single__":
            return tuple(q_arr)
        if arm_key not in ("left", "right"):
            return None
        arms_spec = self._robot_spec.get("arms") if isinstance(self._robot_spec.get("arms"), dict) else {}
        l_meta = arms_spec.get("left")
        r_meta = arms_spec.get("right")
        l_dof = int(l_meta["dof"]) if isinstance(l_meta, dict) and l_meta.get("dof") else len(q_arr) // 2
        r_dof = int(r_meta["dof"]) if isinstance(r_meta, dict) and r_meta.get("dof") else (len(q_arr) - l_dof)
        q_arm = q_arr[:l_dof] if arm_key == "left" else q_arr[l_dof : l_dof + r_dof]
        return tuple(q_arm) if q_arm else None

    def _nonft_arm_goal_sig(
        self, goal: dict[str, Any], arm_key: str, *, prefer_first_waypoint: bool = True
    ) -> tuple[Any, ...] | None:
        """Return canonical commanded target signature (('p', x, y, z) or ('q', ...)) for arm_key.

        When ``prefer_first_waypoint`` is True (incoming trajectory check), uses the FIRST waypoint
        knot so a multi-waypoint trajectory whose first knot continues pushing does not trigger
        retract grace. When False (jam-time capture on ``step_goal``), uses the active
        interpolated ``*_q_target`` at the jam tick.
        """
        if goal.get("hold"):
            return None
        if arm_key == "__single__":
            pos = goal.get("pos")
            if pos is not None:
                return ("p", *(float(v) for v in pos[:3]))
            q_wps = goal.get("q_waypoints") if prefer_first_waypoint else None
            if q_wps:
                return ("q", *(float(v) for v in q_wps[0]))
            q_tgt = goal.get("q_target")
            if q_tgt is not None:
                return ("q", *(float(v) for v in q_tgt))
            return None
        if arm_key not in ("left", "right"):
            return None
        side_pose = goal.get(f"{arm_key}_pose")
        if isinstance(side_pose, dict) and side_pose.get("pos") is not None:
            return ("p", *(float(v) for v in side_pose["pos"][:3]))
        side_pos = goal.get(f"{arm_key}_pos")
        if side_pos is not None:
            return ("p", *(float(v) for v in side_pos[:3]))
        side_wps = goal.get(f"{arm_key}_q_waypoints") if prefer_first_waypoint else None
        if side_wps:
            return ("q", *(float(v) for v in side_wps[0]))
        side_q = goal.get(f"{arm_key}_q_target")
        if side_q is not None:
            return ("q", *(float(v) for v in side_q))
        if goal.get("pos") is not None and self._single_active_arm_for_goal(goal) == arm_key:
            return ("p", *(float(v) for v in goal["pos"][:3]))
        q_wps_full = goal.get("q_waypoints") if prefer_first_waypoint else None
        if q_wps_full:
            q_arm = self._slice_arm_q(q_wps_full[0], arm_key)
            if q_arm:
                return ("q", *q_arm)
        q_full = goal.get("q_target")
        if q_full is not None:
            q_arm = self._slice_arm_q(q_full, arm_key)
            if q_arm:
                return ("q", *q_arm)
        return None

    def _capture_nonft_jam_state(
        self,
        step_goal: dict[str, Any],
        rec: dict[str, Any],
        arm_key: str,
        *,
        ee_pose_fn: Any,
        ee_pose_takes_arm: bool,
    ) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
        """Record both (jammed_q, jammed_pos) using active target at jam tick + live state for the other modality."""
        cmd_sig = self._nonft_arm_goal_sig(step_goal, arm_key, prefer_first_waypoint=False)
        jammed_q: tuple[float, ...] | None = (
            tuple(float(v) for v in cmd_sig[1:]) if cmd_sig is not None and cmd_sig[0] == "q" else None
        )
        jammed_pos: tuple[float, ...] | None = (
            tuple(float(v) for v in cmd_sig[1:]) if cmd_sig is not None and cmd_sig[0] == "p" else None
        )
        if jammed_q is None:
            q_raw = rec.get("q")
            if q_raw is None:
                q_raw = self._current_q()
            jammed_q = self._slice_arm_q(q_raw, arm_key)
        if jammed_pos is None:
            if callable(ee_pose_fn) and (arm_key == "__single__" or ee_pose_takes_arm or not getattr(self.env, "dual_arm", False)):
                try:
                    p_live, _, _ = (
                        ee_pose_fn(arm_key)
                        if (arm_key in ("left", "right") and ee_pose_takes_arm)
                        else ee_pose_fn()
                    )
                    jammed_pos = tuple(float(v) for v in np.asarray(p_live, dtype=np.float64).reshape(-1)[:3])
                except Exception:
                    jammed_pos = None
            if jammed_pos is None and arm_key == "__single__" and rec.get("ee_pos") is not None:
                jammed_pos = tuple(
                    float(v) for v in np.asarray(rec["ee_pos"], dtype=np.float64).reshape(-1)[:3]
                )
        return jammed_q, jammed_pos

    @staticmethod
    def _is_material_nonft_retract(
        jammed_q: tuple[float, ...] | None,
        jammed_pos: tuple[float, ...] | None,
        new_sig: tuple[Any, ...] | None,
    ) -> bool:
        """Compare 'p' targets against jammed_pos (>= 0.015 m, dz >= -0.002 m) and 'q' against jammed_q (>= 0.03 rad)."""
        if new_sig is None:
            return False
        if new_sig[0] == "p":
            if jammed_pos is None:
                return False
            a = np.asarray(jammed_pos, dtype=np.float64)
            b = np.asarray(new_sig[1:], dtype=np.float64)
            return (a.shape == b.shape
                    and float(np.linalg.norm(b - a)) >= 0.015
                    and (a.size < 3 or float(b[2] - a[2]) >= -0.002))
        if new_sig[0] == "q":
            if jammed_q is None:
                return False
            a = np.asarray(jammed_q, dtype=np.float64)
            b = np.asarray(new_sig[1:], dtype=np.float64)
            return a.shape == b.shape and float(np.linalg.norm(b - a)) >= 0.03
        return False

    def _single_active_arm_for_goal(self, step_goal: dict[str, Any]) -> str | None:
        """Return 'left' or 'right' when step_goal actuates only one arm; else None."""
        if bool(getattr(self.env, "dual_arm", False)) and (
            "q_target" in step_goal or "q_waypoints" in step_goal
        ):
            return None
        goal_arm = step_goal.get("arm")
        has_single_pose = "pos" in step_goal or "pose_target" in step_goal or "ee_pose" in step_goal
        actuated = [
            side for side in _SIDES
            if (has_single_pose and goal_arm == side)
            or any(
                step_goal.get(key) is not None
                for key in (f"{side}_pose", f"{side}_pos", f"{side}_q_target", f"{side}_q_waypoints",
                            f"gripper_{side}_m", f"{side}_gripper")
            )
        ]
        if actuated:
            return actuated[0] if len(actuated) == 1 else None
        if goal_arm in ("left", "right") and "q_target" not in step_goal and "q_waypoints" not in step_goal:
            return str(goal_arm)
        if bool(getattr(self.env, "dual_arm", False)) and has_single_pose:
            raw_active = getattr(self.env, "active_arm", None)
            env_active = raw_active() if callable(raw_active) else raw_active
            if env_active in ("left", "right"):
                return str(env_active)
            if env_active in ("dual", None):
                return "right"
        return None

    def _resolve_gripper_width_m(self, cmd: str | float) -> float:
        spec_range = (
            self._robot_spec.get("gripper_width_range_m")
            or self._public_scene_dict.get("gripper_width_range_m")
        )
        default_min = (
            float(spec_range[0])
            if isinstance(spec_range, (list, tuple)) and len(spec_range) >= 2
            else GRIPPER_MIN_WIDTH_M
        )
        default_max = (
            float(spec_range[1])
            if isinstance(spec_range, (list, tuple)) and len(spec_range) >= 2
            else GRIPPER_MAX_WIDTH_M
        )
        g_min = float(getattr(self.env, "gripper_min_width_m", default_min))
        g_max = float(getattr(self.env, "gripper_max_width_m", default_max))
        if cmd == "open":
            return g_max
        if cmd == "close":
            return g_min
        return float(cmd)

    def _step_kinematic(
        self,
        step_goal: dict[str, Any],
        tgt_pos: np.ndarray | None,
        tgt_R: np.ndarray | None,
    ) -> dict[str, Any]:
        """Step a non-torque kinematic or dual-arm backend cleanly."""
        try:
            return self._step_kinematic_inner(step_goal, tgt_pos, tgt_R)
        except BaseException as exc:
            self._record_fatal_env_error(exc)
            raise

    def _step_kinematic_inner(
        self,
        step_goal: dict[str, Any],
        tgt_pos: np.ndarray | None,
        tgt_R: np.ndarray | None,
    ) -> dict[str, Any]:

        def _extract_pose(val: Any) -> tuple[Any, Any]:
            if isinstance(val, dict):
                pos_v = val.get("pos")
                quat_v = val.get("quat_wxyz")
                if quat_v is None and val.get("euler_xyz") is not None:
                    xyzw = Rotation.from_euler("xyz", val["euler_xyz"]).as_quat()
                    quat_v = _wxyz(xyzw)
                return pos_v, quat_v
            return val, None

        def _inject_optional_kwargs(fn: Any, kw: dict[str, Any], step_goal_: dict[str, Any]) -> None:
            params = inspect.signature(fn).parameters
            if "gripper" in params and "gripper_cmd" in step_goal_:
                kw["gripper"] = step_goal_["gripper_cmd"]
            if "gripper_width_m" in params and "gripper_width_m" in step_goal_:
                kw["gripper_width_m"] = step_goal_["gripper_width_m"]
            if "duration_s" in params:
                kw["duration_s"] = getattr(self, "_control_dt", CONTROL_DT)

        grip = {key: step_goal.get(key) for key in ("gripper_left_m", "gripper_right_m")}
        _drive_keys = (
            "left_arm_drive",
            "right_arm_drive",
            "left_gripper_drive",
            "right_gripper_drive",
            "gripper_slew_step",
        )

        def _drive_kwargs_for(fn: Any) -> dict[str, Any]:
            present = {k: step_goal[k] for k in _drive_keys if step_goal.get(k) is not None}
            if not present:
                return {}
            params = inspect.signature(fn).parameters
            return {k: v for k, v in present.items() if k in params}

        def step_joints(q_left=None, q_right=None):
            fn = self.env.step_joint_targets
            return fn(q_left=q_left, q_right=q_right, **grip, **_drive_kwargs_for(fn))

        if any(k in step_goal for k in ("left_pose", "right_pose", "left_pos", "right_pos")):
            pose = {}
            joints = {}
            for side in _SIDES:
                pos, quat = _extract_pose(step_goal.get(f"{side}_pose"))
                pose[f"{side}_pos"] = step_goal.get(f"{side}_pos", pos)
                pose[f"{side}_quat_wxyz"] = step_goal.get(f"{side}_quat_wxyz", quat)
                joints[f"q_{side}"] = step_goal.get(f"{side}_q_target")
            if any(joints[f"q_{side}"] is not None and pose[f"{side}_pos"] is None for side in _SIDES):
                if hasattr(self.env, "step_dual_pose"):
                    dual_fn = self.env.step_dual_pose
                    dual_params = inspect.signature(dual_fn).parameters
                    if "q_left" in dual_params and "q_right" in dual_params:
                        return dual_fn(**pose, **joints, **grip, **_drive_kwargs_for(dual_fn))
                if hasattr(self.env, "solve_arm_ik") and hasattr(self.env, "step_joint_targets"):
                    ik_params = inspect.signature(self.env.solve_arm_ik).parameters
                    ik_kw = {"continuous": True} if "continuous" in ik_params else {}
                    ik_info: dict[str, Any] = {}
                    for side in _SIDES:
                        pos = pose[f"{side}_pos"]
                        if pos is not None:
                            joints[f"q_{side}"], ok, err = self.env.solve_arm_ik(
                                side, pos, pose[f"{side}_quat_wxyz"], **ik_kw
                            )
                            ik_info[side] = {"ok": bool(ok), "err": float(err)}
                    out = step_joints(**joints)
                    if ik_info and isinstance(out, dict):
                        out["ik"] = ik_info
                    return out
            if hasattr(self.env, "step_dual_pose"):
                dual_fn = self.env.step_dual_pose
                return dual_fn(**pose, **grip, **_drive_kwargs_for(dual_fn))

        if any(k in step_goal for k in ("left_q_target", "right_q_target")):
            if hasattr(self.env, "step_joint_targets"):
                return step_joints(step_goal.get("left_q_target"), step_goal.get("right_q_target"))
        if step_goal.get("dual_gripper_only") and hasattr(self.env, "step_joint_targets"):
            return step_joints()

        def _call_step_arm_pose(pos: np.ndarray, quat: Any) -> dict[str, Any]:
            fn = self.env.step_arm_pose
            kw = {}
            if "gripper_width_m" in inspect.signature(fn).parameters and "gripper_width_m" in step_goal:
                kw["gripper_width_m"] = step_goal["gripper_width_m"]
            return fn(step_goal.get("arm"), pos, quat, **kw)

        def _call_step_ee_pose(pos_val: np.ndarray, R_val: np.ndarray | None, quat_val: Any) -> dict[str, Any]:
            fn = self.env.step_ee_pose
            params = inspect.signature(fn).parameters
            param_names = list(params.keys())
            kw: dict[str, Any] = {}
            _inject_optional_kwargs(fn, kw, step_goal)
            if len(param_names) >= 2 and param_names[1] == "target_R":
                return fn(pos_val, R_val, **kw)
            return fn(pos_val, quat_val, **kw)

        if step_goal.get("gripper_only"):
            if hasattr(self.env, "step_joint_targets") and not hasattr(self.env, "control_mode"):
                return step_joints()
            if hasattr(self.env, "step_joint_target") and not hasattr(self.env, "control_mode"):
                fn = self.env.step_joint_target
                kw = {}
                _inject_optional_kwargs(fn, kw, step_goal)
                return fn(self._current_q(), **kw)
            if hasattr(self.env, "step_joint_pos") and not self._supports_ee_pose_targets():
                fn = self.env.step_joint_pos
                kw = {}
                _inject_optional_kwargs(fn, kw, step_goal)
                return fn(self._current_q(), **kw)
            ee_now, R_now, quat_now = self.env.ee_pose()
            if hasattr(self.env, "step_ee_pose"):
                return _call_step_ee_pose(ee_now, R_now, quat_now)
            if hasattr(self.env, "step_arm_pose"):
                return _call_step_arm_pose(ee_now, quat_now)
            if hasattr(self.env, "step_dual_pose"):
                dual_fn = self.env.step_dual_pose
                return dual_fn(**grip, **_drive_kwargs_for(dual_fn))

        if tgt_pos is not None:
            quat = step_goal.get("quat_wxyz")
            if quat is None and tgt_R is not None:
                xyzw = Rotation.from_matrix(tgt_R).as_quat()
                quat = _wxyz(xyzw)
            if (
                bool(getattr(self.env, "dual_arm", False))
                and hasattr(self.env, "step_dual_pose")
                and step_goal.get("_dual_ee_arm") in ("left", "right")
            ):
                side = step_goal["_dual_ee_arm"]
                pose = {f"{side}_pos": tgt_pos, f"{side}_quat_wxyz": quat}
                dual_fn = self.env.step_dual_pose
                return dual_fn(**pose, **grip, **_drive_kwargs_for(dual_fn))
            if hasattr(self.env, "step_arm_pose"):
                return _call_step_arm_pose(tgt_pos, quat)
            if hasattr(self.env, "step_ee_pose"):
                return _call_step_ee_pose(tgt_pos, tgt_R, quat)
        if "q_target" in step_goal:
            q_tgt = np.asarray(step_goal["q_target"], dtype=np.float64).reshape(-1)
            if hasattr(self.env, "step_joint_targets"):
                fn = self.env.step_joint_targets
                params = inspect.signature(fn).parameters
                if "q_left" in params and "q_right" in params:
                    if bool(getattr(self.env, "dual_arm", False)):
                        half = q_tgt.size // 2
                        return fn(q_left=q_tgt[:half], q_right=q_tgt[half:], **grip, **_drive_kwargs_for(fn))
                else:
                    return fn(q_tgt)
            for fn_name in ("step_joint_pos", "step_joint_target"):
                if hasattr(self.env, fn_name):
                    fn = getattr(self.env, fn_name)
                    kw = {}
                    _inject_optional_kwargs(fn, kw, step_goal)
                    return fn(q_tgt, **kw)
        if step_goal.get("hold") and hasattr(self.env, "step_dual_pose") and step_goal.get("arm") == "dual":
            dual_fn = self.env.step_dual_pose
            return dual_fn(**grip, **_drive_kwargs_for(dual_fn))
        ee_now, R_now, quat_now = self.env.ee_pose()
        if hasattr(self.env, "step_arm_pose"):
            return _call_step_arm_pose(ee_now, quat_now)
        if hasattr(self.env, "step_ee_pose"):
            return _call_step_ee_pose(ee_now, R_now, quat_now)
        raise RuntimeError(f"Kinematic env {type(self.env).__name__} exposes no kinematic step method")

    def _dual_targets_within_tolerance(
        self,
        dual_targets: dict[str, dict[str, Any]],
        *,
        stop_cond: StopConditions,
        rec: dict[str, Any],
        ee_pose_fn: Any,
        ee_pose_takes_arm: bool,
    ) -> bool:
        """Return True iff every commanded arm in ``dual_targets`` satisfies its requested tolerance."""
        if not dual_targets:
            return False
        arms_state: dict[str, Any] | None = None
        need_arms_state = any(
            "pos" in tgt and not (ee_pose_takes_arm and callable(ee_pose_fn))
            for tgt in dual_targets.values()
        )
        if need_arms_state and hasattr(self.env, "read_state"):
            try:
                st = self.env.read_state()
                if isinstance(st, dict) and isinstance(st.get("arms"), dict):
                    arms_state = st["arms"]
            except Exception:
                arms_state = None
        q_now_full = rec["q"]
        for side, tgt in dual_targets.items():
            has_pos_tgt = "pos" in tgt
            has_q_tgt = "q" in tgt
            if has_pos_tgt:
                pos_tol = stop_cond.pos_tol_m
                ori_tol = stop_cond.ori_tol_rad if tgt.get("R") is not None else None
                if pos_tol is None and ori_tol is None:
                    return False
                tcp_pos_arr: np.ndarray | None = None
                R_side: np.ndarray | None = None
                if ee_pose_takes_arm and callable(ee_pose_fn):
                    p_side, R_s, _ = ee_pose_fn(side)
                    tcp_pos_arr = np.asarray(p_side, dtype=np.float64).reshape(3)
                    R_side = np.asarray(R_s, dtype=np.float64).reshape(3, 3)
                elif isinstance(arms_state, dict) and isinstance(arms_state.get(side), dict):
                    arm_st = arms_state[side]
                    if arm_st.get("tcp_pos_m") is not None:
                        tcp_pos_arr = np.asarray(arm_st["tcp_pos_m"], dtype=np.float64).reshape(3)
                    if arm_st.get("tcp_quat_wxyz") is not None:
                        R_side = quat_wxyz_to_rot(
                            np.asarray(arm_st["tcp_quat_wxyz"], dtype=np.float64).reshape(4)
                        )
                if pos_tol is not None and (
                    tcp_pos_arr is None or float(np.linalg.norm(tgt["pos"] - tcp_pos_arr)) > pos_tol
                ):
                    return False
                if ori_tol is not None and (
                    R_side is None or float(np.linalg.norm(orientation_error_world(R_side, tgt["R"]))) > ori_tol
                ):
                    return False
            if has_q_tgt:
                if stop_cond.q_tol_rad is None:
                    return False
                q_tgt_s = tgt["q"]
                q_side_tuple = self._slice_arm_q(q_now_full, side)
                if q_side_tuple is not None and len(q_side_tuple) == len(q_tgt_s):
                    q_side_arr = np.asarray(q_side_tuple, dtype=np.float64)
                else:
                    q_side_arr = _side_q(q_now_full, side, len(q_tgt_s))
                if float(np.linalg.norm(q_tgt_s - q_side_arr)) > stop_cond.q_tol_rad:
                    return False
            if not has_pos_tgt and not has_q_tgt:
                return False
        return True

    def _expected_side_dof(self, side: str) -> int:
        arms_spec = self._robot_spec.get("arms") if isinstance(self._robot_spec.get("arms"), dict) else {}
        s_meta = arms_spec.get(side)
        if isinstance(s_meta, dict) and s_meta.get("dof"):
            return int(s_meta["dof"])
        return self._arm_dof // 2 if (self._arm_dof >= 2 and self._arm_dof % 2 == 0) else self._arm_dof

    def _normalize_dual_joint_req(self, req: ExecuteInput) -> ExecuteInput:
        """Rewrite explicit unilateral dual_arm.arm + top-level q_target/q_waypoints into dual_arm.*_q_*."""
        if (
            req.dual_arm is None
            or req.dual_arm.arm not in ("left", "right")
            or (req.q_target is None and req.q_waypoints is None)
            or not bool(getattr(self.env, "dual_arm", False))
        ):
            return req
        side = req.dual_arm.arm
        expected_dof = self._expected_side_dof(side)
        if req.q_target is not None:
            if len(req.q_target) != expected_dof:
                raise ValueError(
                    f"q_target length {len(req.q_target)} does not match {side} arm DoF ({expected_dof}); "
                    f"omit dual_arm.arm or use 'dual' for a full {self._arm_dof}-DoF [left, right] target"
                )
            da_new = req.dual_arm.model_copy(update={f"{side}_q_target": req.q_target})
            return req.model_copy(update={"q_target": None, "dual_arm": da_new})
        assert req.q_waypoints is not None
        for idx, wp in enumerate(req.q_waypoints):
            if len(wp) != expected_dof:
                raise ValueError(
                    f"q_waypoints[{idx}] length {len(wp)} does not match {side} arm DoF ({expected_dof}); "
                    f"omit dual_arm.arm or use 'dual' for a full {self._arm_dof}-DoF [left, right] trajectory"
                )
        da_new = req.dual_arm.model_copy(update={f"{side}_q_waypoints": req.q_waypoints})
        return req.model_copy(update={"q_waypoints": None, "dual_arm": da_new})

    def _schedule_motion(
        self,
        req: ExecuteInput,
        *,
        tick_traj: _TickTrajectory | None = None,
    ) -> _MotionPlan:

        if req.camera_names is not None:
            avail_cams = set(self.env.camera_names)
            unknown_cams = [c for c in req.camera_names if c not in avail_cams]
            if unknown_cams:
                raise ValueError(
                    f"unknown camera_names {unknown_cams!r}; available={list(self.env.camera_names)}"
                )

        mode = (
            self.controller.params.mode
            if self.controller is not None
            else str(getattr(self.env, "default_control_mode", "kinematic_ee_pose"))
        )
        has_motion_goal = (
            req.ee_poses is not None
            or req.q_target is not None
            or req.q_waypoints is not None
            or req.dual_arm is not None
            or req.custom_goal is not None
        )
        is_dual_arm = bool(getattr(self.env, "dual_arm", False))
        if req.dual_arm is not None and not is_dual_arm:
            raise ValueError("dual_arm is only supported on dual-arm robots")
        if req.q_target is not None and len(req.q_target) != self._arm_dof:
            hint = (
                "; set dual_arm.arm='left' or 'right' for a single-arm joint target"
                if is_dual_arm and len(req.q_target) in (self._expected_side_dof("left"), self._expected_side_dof("right"))
                else ""
            )
            raise ValueError(
                f"q_target length {len(req.q_target)} does not match robot arm DoF ({self._arm_dof}){hint}"
            )
        if req.q_waypoints is not None:
            for idx, wp in enumerate(req.q_waypoints):
                if len(wp) != self._arm_dof:
                    hint = (
                        "; set dual_arm.arm='left' or 'right' for a single-arm joint trajectory"
                        if is_dual_arm and len(wp) in (self._expected_side_dof("left"), self._expected_side_dof("right"))
                        else ""
                    )
                    raise ValueError(
                        f"q_waypoints[{idx}] length {len(wp)} does not match robot arm DoF ({self._arm_dof}){hint}"
                    )

        stops = req.stop_conditions
        if stops is not None and not self._supports_force_stops and (
            stops.max_force_n is not None or stops.min_force_n is not None
        ):
            raise ValueError(
                "stop_conditions.max_force_n / min_force_n is not supported because this environment "
                "has no live F/T sensor (has_ft_sensor=False) or calibrated contact force"
            )

        if not self._supports_direct_torque:
            if (req.q_target is not None or req.q_waypoints is not None) and not self._supports_joint_targets():
                raise ValueError(
                    f"q_target / q_waypoints is not supported on this EE-only backend "
                    f"({type(self.env).__name__}); pass ee_poses instead"
                )
            if req.ee_poses is not None and not self._supports_ee_pose_targets():
                raise ValueError(
                    f"ee_poses is not supported on this joint-only backend "
                    f"({type(self.env).__name__}); pass q_target or q_waypoints instead"
                )
            if req.dual_arm is not None:
                da_chk = req.dual_arm
                if any(getattr(da_chk, field) is not None for field in _DUAL_MOTION_FIELDS[2:]) and not self._supports_joint_targets():
                    raise ValueError(
                        f"dual_arm joint targets are not supported on {type(self.env).__name__}"
                    )
                if any(getattr(da_chk, field) is not None for field in _DUAL_MOTION_FIELDS[:2]) and not self._supports_ee_pose_targets():
                    raise ValueError(
                        f"dual_arm pose targets are not supported on {type(self.env).__name__}"
                    )

        if has_motion_goal and self._supports_direct_torque and self.controller is not None:
            if mode in ("osc", "ik_pd") and req.ee_poses is None:
                hint = " (call set_controller(mode='joint_pd') for joint targets)" if self.can_set_controller else ""
                raise ValueError(f"controller mode {mode!r} requires 'ee_poses'{hint}")
            if mode == "joint_pd" and req.q_target is None and req.q_waypoints is None:
                hint = " (call set_controller(mode='osc') for 'ee_poses')" if self.can_set_controller else ""
                raise ValueError(f"controller mode 'joint_pd' requires 'q_target' or 'q_waypoints'{hint}")
        if self.profile == "baseline_move_to" and req.ee_poses is not None and len(req.ee_poses) > 1:
            raise ValueError("baseline_move_to profile allows only 1 target pose per execute call")

        gripper_width_m: float | None = None
        if req.gripper is not None:
            if not getattr(self.env, "has_gripper", False):
                if self._is_wipe_env():
                    raise ValueError(
                        "gripper command is not supported on this robot (WipingGripper has no fingers)"
                    )
                raise ValueError(
                    "gripper command is not supported on this robot (no controllable gripper)"
                )
            gripper_width_m = self._resolve_gripper_width_m(req.gripper)

        stop_cond = req.stop_conditions
        has_active_stop_cond = stop_cond is not None and any(
            getattr(stop_cond, f) is not None
            for f in ("pos_tol_m", "ori_tol_rad", "q_tol_rad", "max_force_n", "min_force_n")
        )
        step_dt = self._control_dt

        standalone_custom_goal = (
            {
                k: v
                for k, v in req.custom_goal.items()
                if k not in ("gripper_only", "dual_gripper_only", "_dual_ee_arm", "_probe_max_vel_mps")
            }
            if req.custom_goal is not None
            else None
        )
        merged_custom_goal = (
            {
                k: v
                for k, v in req.custom_goal.items()
                if k not in _RESERVED_CUSTOM_GOAL_KEYS
            }
            if req.custom_goal
            else None
        )
        segments: list[_Segment] = []
        q_waypoints_floor_steps = 0
        dual_targets: dict[str, dict[str, Any]] = {}
        joint_limits = self._robot_spec.get("joint_limits_rad")
        if joint_limits is None:
            joint_limits = getattr(self.env, "joint_limits", None)
        raw_periodic = self._robot_spec.get("periodic_joints")
        if raw_periodic is None:
            raw_periodic = getattr(self.env, "periodic_joints", None)
        periodic_joints = (
            [bool(v) for v in raw_periodic]
            if isinstance(raw_periodic, (list, tuple, np.ndarray)) and any(bool(v) for v in raw_periodic)
            else None
        )

        def _validate_joint_limits(q: list[float], arm: str | None = None) -> None:
            if joint_limits is None:
                return
            is_dual = bool(getattr(self.env, "dual_arm", False))
            half_dof = self._arm_dof // 2
            limits_offset = half_dof if (is_dual and arm == "right") else 0
            for i, (value, (lo, hi)) in enumerate(zip(q, joint_limits[limits_offset:])):
                if is_dual:
                    side = arm or ("left" if i < half_dof else "right")
                    joint_idx = i - half_dof if arm is None and side == "right" else i
                    label = f"{side} arm joint index {joint_idx} (j{joint_idx + 1})"
                else:
                    label = f"joint index {i} (j{i + 1})"
                if not math.isfinite(float(value)):
                    raise ValueError(f"{label} value {value} rad is not finite")
                p_idx = limits_offset + i
                if periodic_joints is not None and p_idx < len(periodic_joints) and periodic_joints[p_idx]:
                    continue
                if lo < hi and not (lo - 1e-3 <= value <= hi + 1e-3):
                    raise ValueError(
                        f"{label} value {value} rad outside allowed [{lo}, {hi}] rad"
                    )

        ee_arm: str | None = None
        da_grip: dict[str, float] = (
            {
                f"gripper_{side}_m": self._resolve_gripper_width_m(cmd)
                for side in _SIDES
                if (cmd := getattr(req.dual_arm, f"gripper_{side}")) is not None
            }
            if req.dual_arm is not None
            else {}
        )
        if tick_traj is not None:
            has_tick_grip = (
                tick_traj.gripper is not None
                or tick_traj.gripper_left is not None
                or tick_traj.gripper_right is not None
            )
            if has_tick_grip and not getattr(self.env, "has_gripper", False):
                raise ValueError("trajectory .npz gripper array is not supported on this robot (no controllable gripper)")
            if (tick_traj.gripper_left is not None or tick_traj.gripper_right is not None) and not is_dual_arm:
                raise ValueError("trajectory .npz gripper_left/gripper_right are only supported on dual-arm robots")

        plan_tick_traj: tuple[str, _TickTrajectory] | None = None
        if req.ee_poses is not None:
            da_ee = req.dual_arm
            if da_ee is not None:
                if da_ee.arm == "dual":
                    raise ValueError("ee_poses moves a single arm; set dual_arm.arm='left' or 'right'")
                elif da_ee.arm in ("left", "right"):
                    ee_arm = da_ee.arm
                elif da_ee.gripper_left is not None and da_ee.gripper_right is None:
                    ee_arm = "left"
                elif da_ee.gripper_right is not None and da_ee.gripper_left is None:
                    ee_arm = "right"
                else:
                    raise ValueError(
                        "specify dual_arm.arm='left' or 'right' when pairing ee_poses with both gripper_left and gripper_right"
                    )
            if tick_traj is not None and tick_traj.ee_pos is not None:
                ee_pose_fn = getattr(self.env, "ee_pose", None)
                ee_start = np.zeros(3, dtype=np.float64)
                if callable(ee_pose_fn):
                    try:
                        takes_arm = len(inspect.signature(ee_pose_fn).parameters) >= 1
                        ee_start = np.asarray(
                            (ee_pose_fn(ee_arm) if (ee_arm in ("left", "right") and takes_arm) else ee_pose_fn())[0],
                            dtype=np.float64,
                        ).reshape(3)
                    except Exception:
                        ee_start = tick_traj.ee_pos[0]
                _validate_untimed_cartesian_npz_velocity(tick_traj, ee_start, step_dt)
                steps_seg = _tick_traj_natural_steps(tick_traj, step_dt)
                plan_tick_traj = (f"{ee_arm}_" if ee_arm in ("left", "right") else "", tick_traj)
                wp = req.ee_poses[-1]
                g = {"pos": list(wp.pos)}
                if ee_arm in ("left", "right"):
                    g["arm"] = ee_arm
                    g["_dual_ee_arm"] = ee_arm
                g.update(da_grip)
                if wp.quat_wxyz is not None:
                    g["quat_wxyz"] = list(wp.quat_wxyz)
                t_R = _pose_rotation(wp)
                segments.append((g, steps_seg, np.asarray(wp.pos, dtype=np.float64), t_R, None))
            else:
                n_wp = len(req.ee_poses)
                default_wp_dur = req.duration_s / n_wp
                if any(wp.duration_s is not None for wp in req.ee_poses):
                    planned_dur = sum(wp.duration_s if wp.duration_s is not None else default_wp_dur for wp in req.ee_poses)
                    if planned_dur > req.duration_s + 1e-6:
                        raise ValueError(
                            f"sum of ee_poses waypoint durations ({planned_dur:.3f}s) exceeds execute duration_s "
                            f"({req.duration_s:.3f}s); increase duration_s or shorten per-waypoint duration_s"
                        )
                for wp in req.ee_poses:
                    dur = wp.duration_s if wp.duration_s is not None else default_wp_dur
                    steps_wp = max(1, int(round(dur / step_dt)))
                    g = {"pos": list(wp.pos)}
                    if ee_arm in ("left", "right"):
                        g["arm"] = ee_arm
                        g["_dual_ee_arm"] = ee_arm
                    g.update(da_grip)
                    t_R = _pose_rotation(wp)
                    if wp.quat_wxyz is not None:
                        g["quat_wxyz"] = list(wp.quat_wxyz)
                    elif wp.euler_xyz is not None:
                        g["euler_xyz"] = list(wp.euler_xyz)
                        if t_R is not None:
                            g["quat_wxyz"] = rot_to_quat_wxyz(t_R).tolist()
                    segments.append((g, steps_wp, np.asarray(wp.pos, dtype=np.float64), t_R, None))
        elif req.q_waypoints is not None:
            for wp in req.q_waypoints:
                _validate_joint_limits(wp)
            budget_steps = max(1, int(round(req.duration_s / step_dt)))
            if tick_traj is not None:
                _validate_untimed_npz_velocity(tick_traj, self._current_q(), step_dt)
                # Tick-native .npz trajectory: keep natural step length (total_budget_steps enforces duration_s
                # so truncated plans report waypoints_completed=0) with zero duration floor / warp / ramp.
                steps_seg = _tick_traj_natural_steps(tick_traj, step_dt)
                plan_tick_traj = ("", tick_traj)
                g = {
                    "q_target": list(req.q_waypoints[-1]),
                    **da_grip,
                }
            else:
                # Smooth piecewise-linear interpolation across ordered joint-space waypoints.
                steps_seg = budget_steps
                if not has_active_stop_cond:
                    floor_steps = self._q_waypoints_floor_steps(
                        q_start=self._current_q(),
                        waypoints=req.q_waypoints,
                        step_dt=step_dt,
                    )
                    if floor_steps > 0:
                        steps_seg = max(steps_seg, floor_steps)
                        q_waypoints_floor_steps = steps_seg
                g = {"q_waypoints": [list(wp) for wp in req.q_waypoints], "q_target": list(req.q_waypoints[-1]), **da_grip}
            segments.append((g, steps_seg, None, None, None))
        elif req.q_target is not None:
            _validate_joint_limits(req.q_target)
            steps_seg = max(1, int(round(req.duration_s / step_dt)))
            g = {"q_target": list(req.q_target), **da_grip}
            segments.append((g, steps_seg, None, None, None))
        elif req.dual_arm is not None:
            steps_seg = max(1, int(round(req.duration_s / step_dt)))
            da: DualArmGoal = req.dual_arm
            g = {}
            if da.arm is not None:
                g["arm"] = da.arm
            # Validate pose, target, then waypoint fields in schema order.
            side_waypoints = {}
            for field in _DUAL_MOTION_FIELDS:
                value = getattr(da, field)
                if value is None:
                    continue
                side, kind = field.split("_", 1)
                if kind == "pose":
                    pose_dict = value.model_dump(mode="json", exclude_none=True)
                    if "quat_wxyz" not in pose_dict and value.euler_xyz is not None:
                        pose_R = _pose_rotation(value)
                        if pose_R is not None:
                            pose_dict["quat_wxyz"] = rot_to_quat_wxyz(pose_R).tolist()
                    g[field] = pose_dict
                    continue
                expected_dof = self._expected_side_dof(side)
                is_waypoints = kind == "q_waypoints"
                for idx, q in enumerate(value if is_waypoints else (value,)):
                    if len(q) != expected_dof:
                        label = f"{field}[{idx}]" if is_waypoints else field
                        raise ValueError(f"{label} length {len(q)} != {side} arm DoF ({expected_dof})")
                    _validate_joint_limits(q, side)
                if is_waypoints:
                    side_waypoints[side] = value
                    g[field] = [list(q) for q in value]
                    g[f"{side}_q_target"] = list(value[-1])
                else:
                    g[field] = list(value)
            if tick_traj is not None and len(side_waypoints) == 1:
                only_side = next(iter(side_waypoints))
                _validate_untimed_npz_velocity(
                    tick_traj, _side_q(self._current_q(), only_side, tick_traj.q.shape[1]), step_dt
                )
                steps_seg = _tick_traj_natural_steps(tick_traj, step_dt)
                g.pop(f"{only_side}_q_waypoints", None)
                plan_tick_traj = (f"{only_side}_", tick_traj)
            elif not has_active_stop_cond and side_waypoints:
                q_now = self._current_q()
                floor_dual = max(
                    self._q_waypoints_floor_steps(
                        q_start=_side_q(q_now, side, len(wps[0])), waypoints=wps, step_dt=step_dt
                    )
                    for side, wps in side_waypoints.items()
                )
                if floor_dual > 0:
                    steps_seg = q_waypoints_floor_steps = max(steps_seg, floor_dual)
            for side, pose_obj, q_key in (
                ("left", da.left_pose, "left_q_target"),
                ("right", da.right_pose, "right_q_target"),
            ):
                side_tgt: dict[str, Any] = {}
                if pose_obj is not None:
                    side_tgt["pos"] = np.asarray(pose_obj.pos, dtype=np.float64).reshape(3)
                    side_tgt["R"] = _pose_rotation(pose_obj)
                elif q_key in g:
                    side_tgt["q"] = np.asarray(g[q_key], dtype=np.float64).reshape(-1)
                if side_tgt:
                    dual_targets[side] = side_tgt
            g.update(da_grip)
            if not dual_targets and (da.gripper_left is not None or da.gripper_right is not None or req.gripper is not None):
                g["dual_gripper_only"] = True
            segments.append((g, steps_seg, None, None, dual_targets or None))
        elif standalone_custom_goal is not None:
            if self.controller is None:
                raise ValueError(
                    "standalone 'custom_goal' requires an active custom controller "
                    "(call set_controller(mode='custom', ...)) or an explicit motion target"
                )
            steps_seg = max(1, int(round(req.duration_s / step_dt)))
            segments.append((dict(standalone_custom_goal), steps_seg, None, None, None))
        else:
            # Gripper-only or targetless duration_s segment: run custom policy directly or hold current arm posture.
            steps_seg = max(1, int(round(req.duration_s / step_dt)))
            is_custom_ctrl = self.controller is not None and getattr(self.controller, "is_custom", False)
            if is_custom_ctrl and req.gripper is None:
                segments.append(({}, steps_seg, None, None, None))
            elif self.controller is None:
                g = {"hold": True, "gripper_only": True}
                segments.append((g, steps_seg, None, None, None))
            else:
                ee_now, R_now, quat_now = self.env.ee_pose()
                q_now = self._current_q()
                if mode == "ik_pd" and self.controller.params.force_target_z_n is None:
                    g = {"hold_q": q_now.tolist()}
                    segments.append((g, steps_seg, None, None, None))
                elif mode in ("osc", "ik_pd"):
                    g = {"pos": ee_now.tolist(), "quat_wxyz": quat_now.tolist()}
                    segments.append((g, steps_seg, ee_now, R_now, None))
                elif mode == "joint_pd":
                    g = {"q_target": q_now.tolist()}
                    segments.append((g, steps_seg, None, None, None))
                else:
                    g = {
                        "hold": True,
                        "pos": ee_now.tolist(),
                        "quat_wxyz": quat_now.tolist(),
                        "q_target": q_now.tolist(),
                    }
                    segments.append((g, steps_seg, ee_now, R_now, None))
        if merged_custom_goal and (
            req.ee_poses is not None or req.q_waypoints is not None or req.q_target is not None or req.dual_arm is not None
        ):
            segments = [({**merged_custom_goal, **g_seg}, *rest) for g_seg, *rest in segments]

        typed_gripper: dict[str, Any] = dict(da_grip)
        if not self._supports_direct_torque and req.gripper is not None and gripper_width_m is not None:
            is_dual_arm = bool(getattr(self.env, "dual_arm", False))
            if is_dual_arm and req.dual_arm is not None:
                da_g = req.dual_arm
                if da_g.arm in ("left", "right", "dual"):
                    target_side: str | None = da_g.arm
                elif req.ee_poses is not None:
                    target_side = ee_arm
                else:
                    moving = [
                        side for side in _SIDES
                        if any(getattr(da_g, field) is not None
                               for field in _DUAL_MOTION_FIELDS if field.startswith(side + "_"))
                    ]
                    target_side = moving[0] if len(moving) == 1 else None
                if target_side is None:
                    raise ValueError(
                        "ambiguous top-level 'gripper' with bimanual 'dual_arm'; "
                        "specify 'dual_arm.arm' or 'dual_arm.gripper_left'/'gripper_right'"
                    )
                for side in (("left", "right") if target_side == "dual" else (target_side,)):
                    da_side_cmd = getattr(da_g, f"gripper_{side}")
                    if da_side_cmd is not None:
                        da_side_m = self._resolve_gripper_width_m(da_side_cmd)
                        if abs(da_side_m - gripper_width_m) > 1e-6:
                            raise ValueError(
                                f"conflicting gripper commands on {side} arm: top-level gripper={req.gripper!r} "
                                f"({gripper_width_m:.4f} m) vs dual_arm.gripper_{side}={da_side_cmd!r} ({da_side_m:.4f} m)"
                            )
                active_side = target_side
            else:
                active_side = getattr(self.env, "active_arm", "dual") if is_dual_arm else "dual"
                if is_dual_arm and req.ee_poses is not None and active_side not in _SIDES:
                    active_side = getattr(self.env, "_default_arm", "right")
            if is_dual_arm:
                for side in _SIDES:
                    if active_side in (side, "dual"):
                        typed_gripper[f"gripper_{side}_m"] = gripper_width_m
            else:
                typed_gripper["gripper_cmd"] = req.gripper
                typed_gripper["gripper_width_m"] = gripper_width_m
            for g_seg, _, _, _, _ in segments:
                g_seg["gripper_cmd"] = req.gripper
                g_seg["gripper_width_m"] = gripper_width_m
                for side in _SIDES:
                    if not is_dual_arm or active_side in (side, "dual"):
                        g_seg[f"gripper_{side}_m"] = gripper_width_m

        if gripper_width_m is not None:
            is_custom_ctrl = self.controller is not None and getattr(self.controller, "is_custom", False)
            if self._supports_direct_torque:
                # For custom policies, defer request-level gripper target until the first accepted step
                # so an immediate stop=True never latches a new gripper command on a 0-step execute.
                if not is_custom_ctrl:
                    self.env.set_gripper_width(gripper_width_m)  # type: ignore[union-attr]
            else:
                step_fn = (
                    getattr(self.env, "step_arm_pose", None)
                    or getattr(self.env, "step_ee_pose", None)
                    or getattr(self.env, "step_joint_targets", None)
                )
                step_params = inspect.signature(step_fn).parameters if step_fn is not None else {}
                accepts_step_gripper = any(
                    k in step_params
                    for k in ("gripper", "gripper_width_m", "gripper_left_m", "gripper_right_m")
                )
                if not accepts_step_gripper and not is_custom_ctrl and hasattr(self.env, "set_gripper_width"):
                    sgw = self.env.set_gripper_width
                    if "step" in inspect.signature(sgw).parameters:
                        sgw(gripper_width_m, step=False)
                    else:
                        sgw(gripper_width_m)
        return _MotionPlan(
            segments, mode, ee_arm, dual_targets, q_waypoints_floor_steps, gripper_width_m, step_dt, stop_cond,
            plan_tick_traj, typed_gripper,
        )

    def _execute_waypoints(
        self, req: ExecuteInput, plan: _MotionPlan, seg_buffers: dict[str, list[Any]],
        cancel_event: threading.Event | None,
    ) -> _MotionResult:
        segments, mode, ee_arm, _, q_waypoints_floor_steps, gripper_width_m, step_dt, stop_cond, plan_tick_traj, plan_typed_grip = plan
        guard_events: list[str] = []
        stop_trigger = "duration_elapsed"
        error_msg: str | None = None
        waypoints_completed = 0
        had_contact = False
        contact_streak = 0
        gripper_force_guard_streak = 0
        min_contact_thresh = max(
            MIN_FORCE_CONTACT_BASE_N,
            (stop_cond.min_force_n + MIN_FORCE_CONTACT_MARGIN_N)
            if (stop_cond is not None and stop_cond.min_force_n is not None)
            else MIN_FORCE_CONTACT_BASE_N,
        )
        last_target_pos: np.ndarray | None = None
        last_target_R: np.ndarray | None = None
        last_tolerance_checked: list[str] | None = None
        last_q_target: np.ndarray | None = (
            np.asarray(req.q_target, dtype=np.float64)
            if req.q_target is not None
            else (
                np.asarray(req.q_waypoints[-1], dtype=np.float64)
                if req.q_waypoints is not None
                else None
            )
        )

        # Total step cap for this execute call respects req.duration_s (or P1-7 q_waypoints floor) AND episode budget.
        total_budget_steps = max(1, int(round(req.duration_s / step_dt)), q_waypoints_floor_steps)
        planned_total_steps = min(total_budget_steps, max(1, sum(seg[1] for seg in segments))) if segments else total_budget_steps
        steps_executed = 0
        halted = False
        last_ik_status: dict[str, dict[str, Any]] | None = None
        last_policy_info: dict[str, Any] | None = None
        started_in_obs_coll = bool(self._buf_obs_coll and self._buf_obs_coll[-1]) and not self._obs_retreat_grace_used
        started_in_tbl_coll = bool(self._buf_arm_tbl_coll and self._buf_arm_tbl_coll[-1]) and not self._tbl_retreat_grace_used
        is_pure_gripper_exec = bool(
            req.ee_poses is None
            and req.q_target is None
            and req.q_waypoints is None
            and req.custom_goal is None
            and (
                req.dual_arm is None
                or all(getattr(req.dual_arm, field) is None for field in _DUAL_MOTION_FIELDS)
            )
            and (
                req.gripper is not None
                or (
                    req.dual_arm is not None
                    and (req.dual_arm.gripper_left is not None or req.dual_arm.gripper_right is not None)
                )
            )
        )
        max_force_grace_active = False
        max_force_grace_checked = False
        cleared_in_call: set[str] = set()
        nonft_clean_streak: dict[str, int] = {}
        pre_arm_forces: dict[str, Any] | None = None
        try:
            pre_state = self.env.read_state()
            pre_exec_force_n = float(pre_state.get("force_norm_n", 0.0))
            if isinstance(pre_state.get("arm_force_norm_n"), dict):
                pre_arm_forces = pre_state["arm_force_norm_n"]
            elif isinstance(pre_state.get("arms"), dict):
                arm_f = {
                    side: float(ad["force_norm_n"])
                    for side, ad in pre_state["arms"].items()
                    if isinstance(ad, dict) and ad.get("force_norm_n") is not None
                }
                if arm_f:
                    pre_arm_forces = arm_f
                    pre_exec_force_n = max(arm_f.values())
        except Exception:
            pre_state, pre_exec_force_n = {}, 0.0
        if not self._supports_direct_torque:
            pre_guard_n = float(self.env.scene.force_guard_n)
            if isinstance(pre_arm_forces, dict):
                for side, f_val in pre_arm_forces.items():
                    if float(f_val) < pre_guard_n:
                        self._clear_nonft_grace(side)
            elif pre_exec_force_n < pre_guard_n:
                self._clear_nonft_grace()
        is_custom_ctrl = self.controller is not None and getattr(self.controller, "is_custom", False)
        if not self._supports_direct_torque and not is_custom_ctrl and hasattr(self.env, "reset_joint_drives"):
            self.env.reset_joint_drives()

        def _retract_stage_for_goal(arm_key: str, goal_dict: dict[str, Any]) -> int | None:
            rec_state = self._nonft_retract_state.get(arm_key)
            if rec_state is None or arm_key not in self._nonft_guard_state:
                return None
            jammed_q, jammed_pos, retract_stage = rec_state
            if retract_stage >= 2:
                return None
            new_sig = self._nonft_arm_goal_sig(goal_dict, arm_key)
            is_home = bool(
                new_sig is not None
                and new_sig[0] == "q"
                and new_sig[1:]
                and max(abs(float(v)) for v in new_sig[1:]) <= 0.05
            )
            if retract_stage >= 1 and not is_home:
                return None
            if self._is_material_nonft_retract(jammed_q, jammed_pos, new_sig):
                return 2 if is_home else 1
            return None

        retract_eligible_arms: dict[str, int] = {}
        if not self._supports_direct_torque and not is_custom_ctrl and not is_pure_gripper_exec and segments:
            first_goal = segments[0][0]
            for arm_key in list(self._nonft_retract_state):
                stage = _retract_stage_for_goal(arm_key, first_goal)
                if stage is not None:
                    retract_eligible_arms[arm_key] = stage
        prev_arm_widths: dict[str, float] = {}
        if isinstance(pre_state.get("arms"), dict):
            for side, a_st in pre_state["arms"].items():
                if isinstance(a_st, dict) and a_st.get("gripper_width_m") is not None:
                    prev_arm_widths[str(side)] = float(a_st["gripper_width_m"])
        prev_single_width: float | None = (
            float(pre_state["gripper_width_m"])
            if pre_state.get("gripper_width_m") is not None
            else None
        )
        pending_req_gripper_m = gripper_width_m if is_custom_ctrl else None

        ee_pose_fn = getattr(self.env, "ee_pose", None)
        ee_pose_takes_arm = False
        if callable(ee_pose_fn):
            try:
                ee_pose_takes_arm = len(inspect.signature(ee_pose_fn).parameters) >= 1
            except Exception:
                ee_pose_takes_arm = False
        query_ee_arm = (
            ee_arm
            if ee_arm in ("left", "right")
            and bool(getattr(self.env, "dual_arm", False))
            and ee_pose_takes_arm
            else None
        )

        def _pre_force(side: str) -> float:
            if isinstance(pre_arm_forces, dict) and side in pre_arm_forces:
                return float(pre_arm_forces[side])
            return pre_exec_force_n

        def _remember_jam(side: str, step_goal: dict[str, Any], rec: dict[str, Any]) -> None:
            jq, jp = self._capture_nonft_jam_state(
                step_goal, rec, side, ee_pose_fn=ee_pose_fn, ee_pose_takes_arm=ee_pose_takes_arm
            )
            self._nonft_retract_state[side] = (jq, jp, 0)

        def _halt(trigger: str, event: str, damping_steps: int) -> None:
            nonlocal stop_trigger, steps_executed, halted
            guard_events.append(event)
            stop_trigger = trigger
            steps_executed += self._damping_halt(steps=damping_steps, seg_buffers=seg_buffers)
            halted = True

        def _stop_at_loop_entry() -> str | None:
            if cancel_event is not None and cancel_event.is_set():
                return "cancelled"
            if steps_executed >= total_budget_steps:
                return "duration_elapsed"
            if getattr(self, "_enforce_sim_time_limit", True) and self.env.sim_time_s >= self.env.scene.max_episode_time_s:
                return "episode_time_limit"
            return None

        for wp_idx, (goal, wp_steps, tgt_pos, tgt_R, seg_dual_targets) in enumerate(segments):
            if halted:
                break
            loop_stop = _stop_at_loop_entry()
            if loop_stop is not None:
                stop_trigger, halted = loop_stop, True
                break
            # Hold the orientation measured at waypoint entry when it was omitted.
            if tgt_pos is not None and tgt_R is None:
                _, cur_R, cur_quat = (
                    self.env.ee_pose(query_ee_arm)
                    if query_ee_arm is not None
                    else self.env.ee_pose()
                )
                goal = {**goal, "quat_wxyz": list(cur_quat)}
                tgt_R = np.array(cur_R, copy=True)
            for side, target in (seg_dual_targets or {}).items():
                if "pos" in target and target["R"] is None:
                    if ee_pose_takes_arm:
                        _, cur_R, cur_quat = ee_pose_fn(side)
                    else:
                        arm_state = self.env.read_state().get("arms", {}).get(side, {})
                        cur_quat = arm_state.get("tcp_quat_wxyz")
                        if cur_quat is None:
                            continue
                        cur_R = quat_wxyz_to_rot(np.asarray(cur_quat))
                    goal = {**goal, f"{side}_quat_wxyz": list(cur_quat)}
                    target["R"] = np.array(cur_R, copy=True)
            has_motion_target = bool(
                req.ee_poses or req.q_target or req.q_waypoints or req.q_waypoints_path or seg_dual_targets
            )
            if req.custom_goal and stop_cond and not has_motion_target:
                if stop_cond.pos_tol_m is not None and goal.get("pos") is not None:
                    tgt_pos = np.asarray(goal["pos"], dtype=np.float64).reshape(3)
                if stop_cond.ori_tol_rad is not None and goal.get("quat_wxyz") is not None:
                    tgt_R = quat_wxyz_to_rot(goal["quat_wxyz"])
                if stop_cond.q_tol_rad is not None and goal.get("q_target") is not None:
                    last_q_target = np.asarray(goal["q_target"], dtype=np.float64).reshape(self._arm_dof)
            last_target_pos = tgt_pos
            last_target_R = tgt_R
            pos_tol = stop_cond.pos_tol_m if stop_cond is not None and tgt_pos is not None else None
            ori_tol = stop_cond.ori_tol_rad if stop_cond is not None and tgt_R is not None else None
            q_tol = stop_cond.q_tol_rad if stop_cond is not None and last_q_target is not None else None
            has_pose_tol = pos_tol is not None or ori_tol is not None
            has_dual_tol = stop_cond is not None and any(
                (stop_cond.pos_tol_m is not None and "pos" in target)
                or (stop_cond.ori_tol_rad is not None and target.get("R") is not None)
                or (stop_cond.q_tol_rad is not None and "q" in target)
                for target in (seg_dual_targets or {}).values()
            )
            has_target_tolerance = has_pose_tol or q_tol is not None or has_dual_tol
            seg_checked_dims: list[str] = []
            last_tolerance_checked = seg_checked_dims if has_motion_target else None
            target_reached = False
            wp_last_ik_status: dict[str, dict[str, Any]] | None = None
            wp_ik_fail_streak = 0
            wp_ik_warned = False
            tick_entry: tuple[str, _TickTrajectory] | None = plan_tick_traj
            is_cartesian_tick = tick_entry is not None and tick_entry[1].ee_pos is not None
            has_multi_q_waypoints = (
                len(goal.get("q_waypoints") or ()) >= 2
                or len(goal.get("left_q_waypoints") or ()) >= 2
                or len(goal.get("right_q_waypoints") or ()) >= 2
            )
            tick_has_variation = (
                tick_entry is not None
                and _tick_traj_len(tick_entry[1]) >= 2
                and any(
                    arr is not None and bool(np.any(arr != arr[0]))
                    for arr in (
                        tick_entry[1].q,
                        tick_entry[1].ee_pos,
                        tick_entry[1].ee_quat_wxyz,
                        tick_entry[1].gripper,
                        tick_entry[1].gripper_left,
                        tick_entry[1].gripper_right,
                    )
                )
            )
            min_q_tol_step = max(0, wp_steps - 1) if (has_multi_q_waypoints or tick_has_variation) else 0

            cartesian_ramps = {}
            if not is_cartesian_tick and self.controller is None and self._full_scene_dict.get("task_family") == "robotwin_manipulation":
                pose_targets = {"": {"pos": tgt_pos, "R": tgt_R}} if tgt_pos is not None else seg_dual_targets
                for side, target in (pose_targets or {}).items():
                    if "pos" not in target:
                        continue
                    arm = side or query_ee_arm
                    start_pos, start_R, _ = ee_pose_fn(arm) if ee_pose_takes_arm else ee_pose_fn()
                    end_R = target["R"] if target["R"] is not None else start_R
                    cartesian_ramps[side] = (
                        np.array(start_pos, copy=True), target["pos"],
                        Slerp([0, 1], Rotation.from_matrix([start_R, end_R])),
                    )

            # Smooth reference ramp for joint_pd / joint waypoints avoids unphysical impulse spikes.
            q_start_wp = self._current_q()
            joint_knots = {}
            if tick_entry is None:
                for prefix in ("", "left_", "right_"):
                    field = f"{prefix}q_waypoints"
                    if field in goal:
                        wps = goal[field]
                        start = _side_q(q_start_wp, prefix[:-1], len(wps[0])) if prefix else q_start_wp
                        knots = np.vstack(
                            [start] + [np.asarray(wp, dtype=np.float64) for wp in wps]
                        )
                        travel = np.max(np.abs(np.diff(knots, axis=0)), axis=1)
                        if travel.sum() < 1e-9:
                            travel = np.ones_like(travel)
                        joint_knots[f"{prefix}q_target"] = (knots, travel, np.r_[0.0, np.cumsum(travel)])

            for local_step in range(wp_steps):
                loop_stop = _stop_at_loop_entry()
                if loop_stop is not None:
                    stop_trigger, halted = loop_stop, True
                    break

                step_goal = dict(goal)
                tick_grip_m: float | None = None
                tick_typed_grip: dict[str, Any] = dict(plan_typed_grip)
                force_guard_n = float(self.env.scene.force_guard_n)
                probe_vel_capped = (
                    mode in ("osc", "ik_pd")
                    and not is_pure_gripper_exec
                    and stop_cond is not None
                    and stop_cond.max_force_n is not None
                    and stop_cond.max_force_n <= PROBE_FORCE_GUARD_FRACTION * force_guard_n
                )
                if probe_vel_capped:
                    step_goal["_probe_max_vel_mps"] = PROBE_MAX_VEL_MPS
                # Reach the reference endpoint with the final 15% available for settling.
                frac = min(1.0, (local_step + 1) / max(1, int(WAYPOINT_RAMP_FRACTION * wp_steps)))
                step_tgt_pos = tgt_pos
                step_tgt_R = tgt_R
                if tick_entry is not None:
                    tick_prefix, tick_obj = tick_entry
                    if is_cartesian_tick:
                        pos_ref, quat_ref, tg_m, tgl_m, tgr_m = _sample_cartesian_tick_trajectory(
                            tick_obj, local_step, step_dt
                        )
                        step_tgt_pos = pos_ref
                        step_goal["pos"] = pos_ref.tolist()
                        if quat_ref is not None:
                            step_goal["quat_wxyz"] = quat_ref.tolist()
                            step_tgt_R = quat_wxyz_to_rot(quat_ref)
                    else:
                        q_ref, tg_m, tgl_m, tgr_m = _sample_tick_trajectory(tick_obj, local_step, step_dt)
                        field = f"{tick_prefix}q_target"
                        step_goal[field] = q_ref if field == "q_target" else q_ref.tolist()
                    if tg_m is not None:
                        tick_grip_m = self._resolve_gripper_width_m(tg_m)
                        if bool(getattr(self.env, "dual_arm", False)):
                            if tick_prefix == "left_":
                                step_goal["gripper_left_m"] = tick_typed_grip["gripper_left_m"] = tick_grip_m
                            elif tick_prefix == "right_":
                                step_goal["gripper_right_m"] = tick_typed_grip["gripper_right_m"] = tick_grip_m
                            else:
                                step_goal["gripper_left_m"] = tick_typed_grip["gripper_left_m"] = tick_grip_m
                                step_goal["gripper_right_m"] = tick_typed_grip["gripper_right_m"] = tick_grip_m
                        else:
                            step_goal["gripper_width_m"] = tick_typed_grip["gripper_width_m"] = tick_grip_m
                            if not self._supports_direct_torque:
                                step_goal["gripper_cmd"] = tick_typed_grip["gripper_cmd"] = tick_grip_m
                    if tgl_m is not None:
                        step_goal["gripper_left_m"] = tick_typed_grip["gripper_left_m"] = self._resolve_gripper_width_m(tgl_m)
                    if tgr_m is not None:
                        step_goal["gripper_right_m"] = tick_typed_grip["gripper_right_m"] = self._resolve_gripper_width_m(tgr_m)
                elif joint_knots:
                    for field, (knots, travel, cumulative) in joint_knots.items():
                        q_ref = self._interp_knots_by_travel(knots, travel, cumulative, frac)
                        step_goal[field] = q_ref if field == "q_target" else q_ref.tolist()
                elif mode == "joint_pd" and "q_target" in goal:
                    alpha = min(1.0, (local_step + 1) / max(1, int(JOINT_TARGET_RAMP_FRACTION * wp_steps)))
                    q_goal_vec = np.asarray(goal["q_target"], dtype=np.float64)
                    step_goal["q_target"] = (1.0 - alpha) * q_start_wp + alpha * q_goal_vec

                eff_step_goal = step_goal
                eff_gripper_width_m = tick_grip_m if tick_grip_m is not None else gripper_width_m
                step_is_gripper_only = is_pure_gripper_exec
                step_pos, step_R = step_tgt_pos, step_tgt_R
                if not self._supports_direct_torque and frac < 1.0 and cartesian_ramps:
                    for side, (start_pos, end_pos, slerp) in cartesian_ramps.items():
                        pos = start_pos + frac * (end_pos - start_pos)
                        rotation = slerp(frac)
                        quat = _wxyz(rotation.as_quat())
                        if side:
                            step_goal[f"{side}_pose"] = {"pos": pos.tolist(), "quat_wxyz": quat}
                        else:
                            step_pos, step_R = pos, rotation.as_matrix()
                            step_goal["pos"] = pos.tolist()
                            step_goal["quat_wxyz"] = quat

                if self.controller is not None and getattr(self.controller, "is_custom", False):
                    step_goal["segment_step"] = steps_executed
                    step_goal["segment_steps_total"] = planned_total_steps
                    step_goal["segment_time_s"] = round(steps_executed * step_dt, 6)
                    if self._supports_direct_torque and tick_grip_m is None and pending_req_gripper_m is not None:
                        step_goal["gripper_width_m"] = pending_req_gripper_m
                    try:
                        custom_act = self.controller.compute_custom_action(
                            self.env,
                            step_goal,
                            supports_direct_torque=self._supports_direct_torque,
                            control_dt_s=step_dt,
                        )
                    except CustomControllerError as exc:
                        if cancel_event is not None and cancel_event.is_set():
                            stop_trigger, halted = "cancelled", True
                            break
                        error_msg = f"{exc.kind}: {exc}"
                        _halt("guard_controller_error", f"controller_error:{exc.kind}", 6)
                        break
                    if cancel_event is not None and cancel_event.is_set():
                        stop_trigger, halted = "cancelled", True
                        break
                    if custom_act.info is not None:
                        last_policy_info = custom_act.info
                    if custom_act.stop:
                        # Apply any same-tick gripper command BEFORE exiting and honor optional brake=True.
                        if self._supports_direct_torque:
                            if custom_act.gripper is not None:
                                if not getattr(self.env, "has_gripper", False):
                                    error_msg = "model: gripper command is not supported on this robot"
                                    _halt("guard_controller_error", "controller_error:model", 6)
                                    break
                                try:
                                    stop_grip_m = self._resolve_gripper_width_m(custom_act.gripper)
                                except ValueError as exc:
                                    error_msg = f"model: {exc}"
                                    _halt("guard_controller_error", "controller_error:model", 6)
                                    break
                                if hasattr(self.env, "set_gripper_width"):
                                    self.env.set_gripper_width(stop_grip_m)
                            if custom_act.brake:
                                steps_executed += self._damping_halt(
                                    steps=DIRECT_TORQUE_BRAKE_STEPS, seg_buffers=seg_buffers
                                )
                        elif any(
                            x is not None
                            for x in (custom_act.gripper, custom_act.gripper_left, custom_act.gripper_right)
                        ):
                            try:
                                applied_stop_goal, stop_is_grip_only, _ = self._build_custom_kinematic_goal(custom_act)
                            except (CustomControllerError, ValueError) as exc:
                                error_msg = f"model: {exc}"
                                _halt("guard_controller_error", "controller_error:model", 0)
                                break
                            if hasattr(self.env, "set_gripper_width"):
                                sgw = self.env.set_gripper_width
                                sgw_params = inspect.signature(sgw).parameters
                                if bool(getattr(self.env, "dual_arm", False)) and "arm" in sgw_params:
                                    for side in _SIDES:
                                        if f"gripper_{side}_m" in applied_stop_goal:
                                            sgw(applied_stop_goal[f"gripper_{side}_m"], arm=side)
                                elif "gripper_width_m" in applied_stop_goal:
                                    sgw(applied_stop_goal["gripper_width_m"])
                            elif stop_is_grip_only:
                                rec_stop = self._normalize_step_record(
                                    self._step_kinematic(applied_stop_goal, None, None),
                                    ee_arm_hint=query_ee_arm or self._single_active_arm_for_goal(applied_stop_goal),
                                )
                                steps_executed += 1
                                self._record_step_trace(
                                    rec_stop, mode=mode, tgt_pos=step_tgt_pos, seg_buffers=seg_buffers,
                                    effective_goal=applied_stop_goal,
                                )
                        stop_trigger = "policy_stop"
                        if custom_act.reason:
                            guard_events.append(f"policy_stop:{custom_act.reason}")
                        halted = True
                        break
                    if self._supports_direct_torque:
                        step_gripper_m: float | None = None
                        if custom_act.gripper is not None:
                            if not getattr(self.env, "has_gripper", False):
                                error_msg = "model: gripper command is not supported on this robot"
                                _halt("guard_controller_error", "controller_error:model", 6)
                                break
                            try:
                                step_gripper_m = self._resolve_gripper_width_m(custom_act.gripper)
                            except ValueError as exc:
                                error_msg = f"model: {exc}"
                                _halt("guard_controller_error", "controller_error:model", 6)
                                break
                            eff_gripper_width_m = step_gripper_m
                            pending_req_gripper_m = None
                        elif tick_grip_m is not None:
                            step_gripper_m = tick_grip_m
                            pending_req_gripper_m = None
                        elif pending_req_gripper_m is not None:
                            step_gripper_m = pending_req_gripper_m
                            pending_req_gripper_m = None
                        assert custom_act.torque is not None
                        rec = self._step_torque_record(custom_act.torque, gripper_width_m=step_gripper_m)
                        if getattr(self, "tool_contract", "clean") == "clean" and step_gripper_m is not None:
                            eff_step_goal = {**step_goal, "gripper_width_m": step_gripper_m}
                        step_is_gripper_only = bool(is_pure_gripper_exec and eff_gripper_width_m is not None)
                    else:
                        try:
                            applied_goal, step_is_gripper_only, applied_grip_m = self._build_custom_kinematic_goal(
                                custom_act
                            )
                        except (CustomControllerError, ValueError) as exc:
                            error_msg = f"model: {exc}"
                            _halt("guard_controller_error", "controller_error:model", 0)
                            break
                        for gk, gv in tick_typed_grip.items():
                            if gk not in applied_goal:
                                applied_goal[gk] = gv
                        eff_step_goal = applied_goal
                        if applied_grip_m is not None:
                            eff_gripper_width_m = applied_grip_m
                        rec = self._normalize_step_record(
                            self._step_kinematic(applied_goal, None, None),
                            ee_arm_hint=query_ee_arm or self._single_active_arm_for_goal(applied_goal),
                        )
                elif self.controller is not None:
                    try:
                        cmd_tau = self.controller.compute_torque(self.env, step_goal)
                    except CustomControllerError as exc:
                        if cancel_event is not None and cancel_event.is_set():
                            stop_trigger, halted = "cancelled", True
                            break
                        error_msg = f"{exc.kind}: {exc}"
                        _halt("guard_controller_error", f"controller_error:{exc.kind}", 6)
                        break
                    if cancel_event is not None and cancel_event.is_set():
                        stop_trigger, halted = "cancelled", True
                        break
                    rec = self._step_torque_record(cmd_tau, gripper_width_m=tick_grip_m)
                    if mode == "ik_pd":
                        ik_st = getattr(self.controller, "_last_ik_status", None)
                        if isinstance(ik_st, dict):
                            last_ik_status = {
                                "arm": {
                                    "ok": bool(ik_st.get("converged", False)),
                                    "err": ik_st.get("pos_err_m"),
                                    **ik_st,
                                }
                            }
                else:
                    rec = self._normalize_step_record(
                        self._step_kinematic(step_goal, step_pos, step_R),
                        ee_arm_hint=query_ee_arm or self._single_active_arm_for_goal(eff_step_goal),
                    )
                steps_executed += 1

                # Record segment & episode traces.
                if rec.get("ik"):
                    last_ik_status = rec["ik"]
                    wp_last_ik_status = last_ik_status
                    try:
                        self.env._last_ik_status = last_ik_status
                    except Exception:
                        pass
                    failed_ik = [
                        (side, st) for side, st in last_ik_status.items()
                        if isinstance(st, dict) and st.get("ok") is False
                    ]
                    wp_ik_fail_streak = (wp_ik_fail_streak + 1) if failed_ik else 0
                else:
                    failed_ik = []
                    wp_ik_fail_streak = 0
                active_arm = self._single_active_arm_for_goal(eff_step_goal)
                self._record_step_trace(
                    rec,
                    mode=mode,
                    tgt_pos=step_tgt_pos,
                    seg_buffers=seg_buffers,
                    active_arm=active_arm,
                    effective_goal=eff_step_goal,
                )
                has_obs_coll = bool(rec["contacts"]["obstacle_contacts"])
                has_tbl_coll = bool(rec["contacts"]["arm_table_contacts"])

                arm_forces = rec.get("arm_force_norm_n")
                if active_arm is not None and isinstance(arm_forces, dict) and active_arm in arm_forces:
                    guard_force_n = float(arm_forces[active_arm])
                    eff_pre_force_n = _pre_force(active_arm)
                else:
                    guard_force_n = float(rec["force_norm_n"])
                    eff_pre_force_n = pre_exec_force_n

                if steps_executed == 1 and eff_pre_force_n >= min_contact_thresh:
                    had_contact = True
                if guard_force_n >= min_contact_thresh:
                    contact_streak += 1
                    if contact_streak >= 2:
                        had_contact = True
                else:
                    contact_streak = 0

                # --- Runner-enforced safety guards (halt motion, NEVER rollback world) ---
                # Report only robot-side physical trigger (never leak internal scene obstacle geom names).
                if not has_obs_coll:
                    self._obs_retreat_grace_used = False
                if not has_tbl_coll:
                    self._tbl_retreat_grace_used = False
                in_obs_retreat_grace = started_in_obs_coll and steps_executed <= 8
                in_tbl_retreat_grace = started_in_tbl_coll and steps_executed <= 8
                if has_obs_coll and in_obs_retreat_grace:
                    self._obs_retreat_grace_used = True
                if has_tbl_coll and in_tbl_retreat_grace:
                    self._tbl_retreat_grace_used = True
                if wp_ik_fail_streak >= IK_FAILURE_GUARD_STREAK and failed_ik and not wp_ik_warned:
                    ik_parts = []
                    for side, st in failed_ik:
                        sub = []
                        if st.get("err") is not None:
                            sub.append(f"err={float(st['err']):.4f}")
                        if st.get("pos_err_m") is not None:
                            sub.append(f"pos={float(st['pos_err_m']):.4f}m")
                        if st.get("ori_err_rad") is not None:
                            sub.append(f"ori={float(st['ori_err_rad']):.4f}rad")
                        if st.get("within_limits") is False:
                            sub.append("joint_limit")
                        if st.get("elbow_table_pen") is True:
                            sub.append("elbow_table_pen")
                        if st.get("dq_exceeded") is True:
                            sub.append("dq_exceeded")
                        ik_parts.append(f"{side}({','.join(sub)})" if sub else str(side))
                    guard_events.append(f"ik_warning:ik_failed({';'.join(ik_parts)})")
                    wp_ik_warned = True
                if has_obs_coll and not in_obs_retreat_grace:
                    hit_links = sorted({pair.split("<->", 1)[0] for pair in rec["contacts"]["obstacle_contacts"]})
                    _halt("guard_obstacle_contact", f"safety_stop:obstacle_link_contact({','.join(hit_links)})", 6)
                    break
                if has_tbl_coll and not in_tbl_retreat_grace:
                    links = ",".join(rec["contacts"]["arm_table_contacts"])
                    _halt("guard_arm_table_contact", f"safety_stop:arm_table_contact({links})", 6)
                    break
                force_guard_n = float(self.env.scene.force_guard_n)
                cur_gw = rec.get("gripper_width_m")
                is_direct_closing_grip = (
                    step_is_gripper_only
                    and self._supports_direct_torque
                    and eff_gripper_width_m is not None
                    and cur_gw is not None
                    and math.isfinite(float(cur_gw))
                    and eff_gripper_width_m < float(cur_gw) - 5e-4
                )
                tripped_arms: list[str] = []
                if self._supports_direct_torque:
                    in_pre_contact_grace = (
                        eff_pre_force_n >= FORCE_GUARD_RETREAT_GRACE_FRACTION * force_guard_n
                        and steps_executed <= FORCE_GUARD_RETREAT_GRACE_STEPS
                        and guard_force_n <= max(force_guard_n * 1.25, eff_pre_force_n * 1.15)
                    )
                    halted_force_n = guard_force_n
                    force_limit_tripped = (
                        not step_is_gripper_only
                        and not in_pre_contact_grace
                        and guard_force_n > force_guard_n
                    )
                else:
                    monitor_idle = (
                        not self._has_ft_sensor
                        and isinstance(arm_forces, dict)
                        and all(side in arm_forces for side in _SIDES)
                    )
                    if not monitor_idle and active_arm is not None and isinstance(arm_forces, dict) and active_arm in arm_forces:
                        arm_channels = [(active_arm, guard_force_n, eff_pre_force_n)]
                    elif isinstance(arm_forces, dict) and any(side in arm_forces for side in _SIDES):
                        arm_channels = [
                            (side, float(arm_forces[side]), (
                                float((pre_arm_forces or {}).get(side, 0.0))
                                if monitor_idle and active_arm is not None and side != active_arm else _pre_force(side)
                            ))
                            for side in _SIDES if side in arm_forces
                        ]
                    else:
                        arm_channels = [
                            (active_arm or "__single__", float(rec["force_norm_n"]), pre_exec_force_n)
                        ]

                    channel_keys = {k for k, _, _ in arm_channels}
                    if isinstance(arm_forces, dict):
                        for side, f_val in arm_forces.items():
                            if side in channel_keys:
                                continue
                            if float(f_val) < force_guard_n:
                                nonft_clean_streak[side] = nonft_clean_streak.get(side, 0) + 1
                                clear_ticks = 2 if (wp_idx == 0 and local_step < 32 and side in retract_eligible_arms) else 1
                                if nonft_clean_streak[side] >= clear_ticks:
                                    self._clear_nonft_grace(side)
                                    retract_eligible_arms.pop(side, None)
                                    cleared_in_call.add(side)
                            else:
                                nonft_clean_streak[side] = 0

                    force_limit_tripped = False
                    halted_force_n = guard_force_n
                    for arm_key, arm_force_n, arm_pre_n in arm_channels:
                        if arm_force_n < force_guard_n:
                            nonft_clean_streak[arm_key] = nonft_clean_streak.get(arm_key, 0) + 1
                            active_retract = (
                                wp_idx == 0
                                and local_step < 32
                                and (
                                    _retract_stage_for_goal(arm_key, eff_step_goal) is not None
                                    if is_custom_ctrl
                                    else arm_key in retract_eligible_arms
                                )
                            )
                            if nonft_clean_streak[arm_key] >= (2 if active_retract else 1):
                                self._clear_nonft_grace(arm_key)
                                retract_eligible_arms.pop(arm_key, None)
                                cleared_in_call.add(arm_key)
                            continue
                        nonft_clean_streak[arm_key] = 0
                        width = eff_step_goal.get(f"gripper_{arm_key}_m") if arm_key in _SIDES else eff_gripper_width_m
                        if step_is_gripper_only and width is not None:
                            cur_w = prev_arm_widths.get(arm_key, prev_single_width if prev_single_width is not None else cur_gw)
                            if (
                                self._has_ft_sensor or arm_force_n <= force_guard_n or cur_w is None
                                or not (width < self._resolve_gripper_width_m("open") - 5e-4 and width <= cur_w + 5e-4)
                            ):
                                continue
                            halted_force_n = max(halted_force_n, arm_force_n) if force_limit_tripped else arm_force_n
                            force_limit_tripped = True
                            tripped_arms.append(arm_key)
                            if arm_key in _SIDES and hasattr(self.env, "gripper_width_m") and hasattr(self.env, "set_gripper_width"):
                                self.env.set_gripper_width(self.env.gripper_width_m(arm_key), arm=arm_key)
                            continue
                        grace_cap_n = force_guard_n * 2.5
                        if arm_key in cleared_in_call:
                            arm_in_grace = False
                        else:
                            if arm_key not in self._nonft_guard_state and arm_pre_n >= force_guard_n:
                                self._nonft_guard_state[arm_key] = (0, arm_pre_n, arm_pre_n)
                            if arm_key not in self._nonft_guard_state:
                                arm_in_grace = False
                            else:
                                g_prev, base_pre, prev_f = self._nonft_guard_state[arm_key]
                                g_step = g_prev + 1
                                grace_cap_n = max(
                                    force_guard_n * 2.5,
                                    min(1000.0, base_pre * 1.35),
                                )
                                eff_retract_stage = (
                                    _retract_stage_for_goal(arm_key, eff_step_goal)
                                    if is_custom_ctrl
                                    else retract_eligible_arms.get(arm_key)
                                )
                                if eff_retract_stage is not None and wp_idx == 0 and local_step < 32:
                                    if local_step < 16:
                                        arm_in_grace = arm_force_n <= max(1000.0, grace_cap_n, prev_f * 1.05)
                                    else:
                                        arm_in_grace = (
                                            arm_force_n <= max(1000.0, grace_cap_n)
                                            and arm_force_n <= prev_f * 1.01
                                        )
                                    if arm_in_grace:
                                        rec_cur = self._nonft_retract_state.get(arm_key)
                                        if rec_cur is not None and rec_cur[2] < eff_retract_stage:
                                            self._nonft_retract_state[arm_key] = (
                                                rec_cur[0],
                                                rec_cur[1],
                                                eff_retract_stage,
                                            )
                                elif arm_force_n > grace_cap_n:
                                    arm_in_grace = False
                                elif g_step <= 12:
                                    arm_in_grace = True
                                elif g_step <= 36:
                                    arm_in_grace = arm_force_n <= prev_f * 0.98
                                else:
                                    arm_in_grace = False
                                self._nonft_guard_state[arm_key] = (g_step, base_pre, arm_force_n)
                                if g_step >= 12 and arm_key not in self._nonft_retract_state:
                                    _remember_jam(arm_key, eff_step_goal, rec)
                        if not arm_in_grace and arm_force_n > force_guard_n:
                            prev_g, prev_base, _ = self._nonft_guard_state.get(
                                arm_key, (1, arm_force_n, arm_force_n)
                            )
                            new_g = max(prev_g, 12) if arm_force_n > grace_cap_n else prev_g
                            new_base = max(prev_base, arm_force_n)
                            self._nonft_guard_state[arm_key] = (new_g, new_base, arm_force_n)
                            if arm_key not in self._nonft_retract_state:
                                _remember_jam(arm_key, eff_step_goal, rec)
                            tripped_arms.append(arm_key)
                            if not force_limit_tripped:
                                force_limit_tripped = True
                                halted_force_n = arm_force_n
                            else:
                                halted_force_n = max(halted_force_n, arm_force_n)
                if is_direct_closing_grip:
                    if guard_force_n > force_guard_n:
                        gripper_force_guard_streak += 1
                    else:
                        gripper_force_guard_streak = 0
                    if (
                        guard_force_n > GRIPPER_FORCE_GUARD_SPIKE_MULT * force_guard_n
                        or gripper_force_guard_streak >= GRIPPER_FORCE_GUARD_STREAK
                    ):
                        if hasattr(self.env, "set_gripper_width"):
                            self.env.set_gripper_width(float(cur_gw))  # type: ignore[union-attr]
                        _halt("guard_force_limit", f"safety_stop:force_limit({guard_force_n:.1f}N>{force_guard_n:.1f}N)", 4)
                        break
                else:
                    gripper_force_guard_streak = 0
                    if force_limit_tripped:
                        _halt("guard_force_limit", f"safety_stop:force_limit({halted_force_n:.1f}N>{force_guard_n:.1f}N)", DIRECT_TORQUE_BRAKE_STEPS)
                        if not self._supports_direct_torque:
                            relax_fn = getattr(self.env, "relax_on_guard_halt", None)
                            if callable(relax_fn):
                                relax_arm = (
                                    tripped_arms[0]
                                    if len(tripped_arms) == 1 and tripped_arms[0] in ("left", "right")
                                    else ("both" if len(tripped_arms) > 1 or active_arm is None else active_arm)
                                )
                                relax_fn(relax_arm)
                        break

                # --- Agent-chosen early-return stop conditions ---
                if (stop_cond is None or stop_cond.max_force_n is None) and guard_force_n < 2.5:
                    self._max_force_grace_used = False
                    self._max_force_grace_start_n = None
                if stop_cond is not None:
                    if stop_cond.max_force_n is not None:
                        if not max_force_grace_checked:
                            max_force_grace_checked = True
                            prev_start_n = getattr(self, "_max_force_grace_start_n", None)
                            if eff_pre_force_n < stop_cond.max_force_n or (
                                prev_start_n is not None and eff_pre_force_n <= prev_start_n - 1.0
                            ):
                                self._max_force_grace_used = False
                                self._max_force_grace_start_n = None
                            if eff_pre_force_n >= stop_cond.max_force_n and not self._max_force_grace_used:
                                max_force_grace_active = True
                        if guard_force_n < stop_cond.max_force_n:
                            max_force_grace_active = False
                            self._max_force_grace_used = False
                            self._max_force_grace_start_n = None
                    in_max_force_retreat_grace = (
                        stop_cond.max_force_n is not None
                        and max_force_grace_active
                        and steps_executed <= 8
                        and guard_force_n <= eff_pre_force_n * 1.10 + 2.0
                    )
                    if in_max_force_retreat_grace:
                        self._max_force_grace_used = True
                        if getattr(self, "_max_force_grace_start_n", None) is None:
                            self._max_force_grace_start_n = float(eff_pre_force_n)
                    if (
                        stop_cond.max_force_n is not None
                        and not in_max_force_retreat_grace
                        and guard_force_n >= stop_cond.max_force_n
                    ):
                        stop_trigger = "max_force_threshold"
                        measured_probe_slow = (
                            rec["dq"].size > 0
                            and float(np.max(np.abs(rec["dq"]))) <= 0.35
                            and (
                                rec.get("ee_vel") is None
                                or len(rec["ee_vel"]) < 3
                                or float(np.linalg.norm(np.asarray(rec["ee_vel"], dtype=np.float64)[:3])) <= 0.12
                            )
                        )
                        if (
                            self._supports_direct_torque
                            and rec["dq"].size > 0
                            and float(np.max(np.abs(rec["dq"]))) > 0.02
                            and not (probe_vel_capped and not is_direct_closing_grip and measured_probe_slow)
                        ):
                            steps_executed += self._damping_halt(steps=4, seg_buffers=seg_buffers)
                        halted = True
                        break
                    if (
                        stop_cond.min_force_n is not None
                        and had_contact
                        and guard_force_n < stop_cond.min_force_n
                    ):
                        stop_trigger = "min_force_threshold"
                        halted = True
                        break
                    opening_complete = self._gripper_opening_complete(eff_step_goal, rec, eff_gripper_width_m)
                    pose_ramp_complete = (not cartesian_ramps or frac >= 1.0) and (
                        not is_cartesian_tick or not tick_has_variation or local_step >= min_q_tol_step
                    )
                    pose_ok = not has_pose_tol
                    if has_pose_tol and pose_ramp_complete and opening_complete:
                        if query_ee_arm is not None:
                            ee_meas, R_now, _ = self.env.ee_pose(query_ee_arm)
                        else:
                            ee_meas = rec["ee_pos"]
                            R_now = self.env.ee_pose()[1] if ori_tol is not None else None
                        if pos_tol is not None and "pos_tol_m" not in seg_checked_dims:
                            seg_checked_dims.append("pos_tol_m")
                        if ori_tol is not None and "ori_tol_rad" not in seg_checked_dims:
                            seg_checked_dims.append("ori_tol_rad")
                        last_tolerance_checked = seg_checked_dims
                        pos_ok = pos_tol is None or float(np.linalg.norm(tgt_pos - ee_meas)) <= pos_tol
                        ori_ok = ori_tol is None or float(np.linalg.norm(orientation_error_world(R_now, tgt_R))) <= ori_tol
                        pose_ok = pos_ok and ori_ok
                        if pose_ok and q_tol is None:
                            target_reached = True
                            break
                    if local_step >= min_q_tol_step and opening_complete:
                        if q_tol is not None:
                            if "q_tol_rad" not in seg_checked_dims:
                                seg_checked_dims.append("q_tol_rad")
                            last_tolerance_checked = seg_checked_dims
                            q_err = float(np.linalg.norm(last_q_target - rec["q"]))
                            if q_err <= q_tol and pose_ok:
                                target_reached = True
                                break
                        if has_dual_tol and pose_ramp_complete:
                            for side, target in sorted((seg_dual_targets or {}).items()):
                                if stop_cond.pos_tol_m is not None and "pos" in target:
                                    d = f"{side}.pos_tol_m"
                                    if d not in seg_checked_dims:
                                        seg_checked_dims.append(d)
                                if stop_cond.ori_tol_rad is not None and target.get("R") is not None:
                                    d = f"{side}.ori_tol_rad"
                                    if d not in seg_checked_dims:
                                        seg_checked_dims.append(d)
                                if stop_cond.q_tol_rad is not None and "q" in target:
                                    d = f"{side}.q_tol_rad"
                                    if d not in seg_checked_dims:
                                        seg_checked_dims.append(d)
                            last_tolerance_checked = seg_checked_dims
                            if self._dual_targets_within_tolerance(
                                seg_dual_targets,
                                stop_cond=stop_cond,
                                rec=rec,
                                ee_pose_fn=ee_pose_fn,
                                ee_pose_takes_arm=ee_pose_takes_arm,
                            ):
                                target_reached = True
                                break
                if isinstance(rec.get("arms"), dict):
                    for side, a_st in rec["arms"].items():
                        if isinstance(a_st, dict) and a_st.get("gripper_width_m") is not None:
                            prev_arm_widths[str(side)] = float(a_st["gripper_width_m"])
                if cur_gw is not None and math.isfinite(float(cur_gw)):
                    prev_single_width = float(cur_gw)

            wp_ik_failed = isinstance(wp_last_ik_status, dict) and any(
                isinstance(v, dict) and v.get("ok") is False for v in wp_last_ik_status.values()
            )
            if target_reached:
                waypoints_completed += 1
                if wp_idx == len(segments) - 1:
                    stop_trigger = "tolerance_reached"
                    if self._supports_direct_torque and tick_entry is None:
                        ee_vel = rec["ee_vel"]
                        jacobian = getattr(self.env, "ee_jacobian", None)
                        if (ee_vel is None or ee_vel.size < 3) and jacobian is not None:
                            ee_vel = jacobian() @ rec["dq"]
                        settled = (
                            ee_vel is not None and ee_vel.size >= 3
                            and np.linalg.norm(ee_vel[:3]) <= 0.04
                            and np.max(np.abs(rec["dq"])) <= 0.15
                        )
                        if not settled:
                            steps_executed += self._damping_halt(steps=4, seg_buffers=seg_buffers)
            elif not halted and not has_target_tolerance and not wp_ik_failed:
                # Keep counting scheduled segments without a target tolerance when IK succeeded.
                # Only a measured tolerance match sets tolerance_reached.
                waypoints_completed += 1

        if not self._supports_direct_torque and not halted:
            for arm_key, streak in nonft_clean_streak.items():
                if streak >= 1:
                    self._clear_nonft_grace(arm_key)

        return _MotionResult(
            steps_executed, waypoints_completed, stop_trigger, guard_events, error_msg, last_ik_status,
            last_target_pos, last_target_R, last_q_target, query_ee_arm, ee_pose_fn, ee_pose_takes_arm,
            last_tolerance_checked, last_policy_info,
        )

    def _motion_residuals(self, plan: _MotionPlan, obs_state: dict[str, Any], motion: _MotionResult):
        ee_arm, dual_targets = plan.ee_arm, plan.dual_targets
        last_ik_status = motion.ik
        last_target_pos, last_target_R, last_q_target = motion.pos, motion.rotation, motion.q
        query_ee_arm, ee_pose_fn = motion.query_arm, motion.ee_pose
        ee_pose_takes_arm = motion.ee_pose_takes_arm
        # Final measured residuals (target minus measured).
        ee_res_vec = None
        ee_res_norm = None
        ee_ori_res = None
        if last_target_pos is not None or last_target_R is not None:
            ee_now, R_now, _ = (
                self.env.ee_pose(query_ee_arm) if query_ee_arm is not None else self.env.ee_pose()
            )
            if last_target_pos is not None:
                diff = last_target_pos - ee_now
                ee_res_vec = np.round(diff, 5).tolist()
                ee_res_norm = round(float(np.linalg.norm(diff)), 5)
            if last_target_R is not None:
                ee_ori_res = round(
                    float(np.linalg.norm(orientation_error_world(R_now, last_target_R))), 5
                )
        q_res_norm = None
        if last_q_target is not None:
            q_now = self._current_q()
            q_res_norm = round(float(np.linalg.norm(last_q_target - q_now)), 5)

        if ee_arm is not None and last_target_pos is not None:
            dual_targets[ee_arm] = {"pos": last_target_pos, "R": last_target_R}

        arm_residuals: dict[str, dict[str, Any]] | None = None
        if dual_targets:
            arms_state = obs_state.get("arms")
            q_now_full = self._current_q()
            built_res: dict[str, dict[str, Any]] = {}
            q_diff_parts: list[np.ndarray] = []
            for side, tgt in dual_targets.items():
                arm_st = arms_state.get(side) if isinstance(arms_state, dict) else None
                entry: dict[str, Any] = {}
                if "pos" in tgt:
                    tcp_pos_arr: np.ndarray | None = None
                    tcp_quat_arr: np.ndarray | None = None
                    if isinstance(arm_st, dict) and arm_st.get("tcp_pos_m") is not None:
                        tcp_pos_arr = np.asarray(arm_st["tcp_pos_m"], dtype=np.float64).reshape(3)
                        if arm_st.get("tcp_quat_wxyz") is not None:
                            tcp_quat_arr = np.asarray(arm_st["tcp_quat_wxyz"], dtype=np.float64).reshape(4)
                    elif ee_pose_takes_arm and callable(ee_pose_fn):
                        p_side, _, q_side_wxyz = ee_pose_fn(side)
                        tcp_pos_arr = np.asarray(p_side, dtype=np.float64).reshape(3)
                        tcp_quat_arr = np.asarray(q_side_wxyz, dtype=np.float64).reshape(4)
                    if tcp_pos_arr is not None:
                        diff_s = tgt["pos"] - tcp_pos_arr
                        entry["ee_pos_residual_m"] = np.round(diff_s, 5).tolist()
                        entry["ee_pos_residual_norm_m"] = round(float(np.linalg.norm(diff_s)), 5)
                        if tgt.get("R") is not None and tcp_quat_arr is not None:
                            R_side = quat_wxyz_to_rot(tcp_quat_arr)
                            entry["ee_ori_residual_rad"] = round(
                                float(np.linalg.norm(orientation_error_world(R_side, tgt["R"]))), 5
                            )
                if "q" in tgt:
                    q_tgt_s = tgt["q"]
                    if isinstance(arm_st, dict) and arm_st.get("q") is not None:
                        q_side_arr = np.asarray(arm_st["q"], dtype=np.float64).reshape(-1)
                    else:
                        q_side_arr = _side_q(q_now_full, side, len(q_tgt_s))
                    q_diff_s = q_tgt_s - q_side_arr
                    q_diff_parts.append(q_diff_s)
                    entry["q_residual_norm_rad"] = round(float(np.linalg.norm(q_diff_s)), 5)
                if last_ik_status and side in last_ik_status:
                    st_side = last_ik_status[side]
                    entry["ik_ok"] = bool(st_side["ok"])
                    entry["ik_err"] = st_side["err"]
                    for src_k, dst_k in (
                        ("pos_err_m", "ik_pos_err_m"),
                        ("ori_err_rad", "ik_ori_err_rad"),
                        ("within_limits", "ik_within_limits"),
                        ("elbow_table_pen", "ik_elbow_table_pen"),
                        ("elbow_down", "ik_elbow_down"),
                        ("dq_exceeded", "ik_dq_exceeded"),
                        ("mode", "ik_mode"),
                    ):
                        if st_side.get(src_k) is not None:
                            entry[dst_k] = st_side[src_k]
                if entry:
                    built_res[side] = entry
            if built_res:
                arm_residuals = built_res
                pose_entries = [v for v in built_res.values() if "ee_pos_residual_norm_m" in v]
                if ee_res_norm is None and pose_entries:
                    if len(pose_entries) == 1:
                        ee_res_vec = pose_entries[0]["ee_pos_residual_m"]
                        ee_res_norm = pose_entries[0]["ee_pos_residual_norm_m"]
                        ee_ori_res = pose_entries[0].get("ee_ori_residual_rad")
                    else:
                        ee_res_norm = max(float(v["ee_pos_residual_norm_m"]) for v in pose_entries)
                        ori_vals = [float(v["ee_ori_residual_rad"]) for v in pose_entries if v.get("ee_ori_residual_rad") is not None]
                        if ori_vals:
                            ee_ori_res = max(ori_vals)
                if q_res_norm is None and q_diff_parts:
                    q_res_norm = round(float(np.linalg.norm(np.concatenate(q_diff_parts))), 5)

        if arm_residuals is None and isinstance(last_ik_status, dict) and last_ik_status:
            ik_only: dict[str, dict[str, Any]] = {}
            for side, st_side in last_ik_status.items():
                if isinstance(st_side, dict):
                    e: dict[str, Any] = {"ik_ok": bool(st_side.get("ok", False)), "ik_err": st_side.get("err")}
                    for src_k, dst_k in (
                        ("pos_err_m", "ik_pos_err_m"),
                        ("ori_err_rad", "ik_ori_err_rad"),
                        ("within_limits", "ik_within_limits"),
                        ("elbow_table_pen", "ik_elbow_table_pen"),
                        ("elbow_down", "ik_elbow_down"),
                        ("dq_exceeded", "ik_dq_exceeded"),
                        ("mode", "ik_mode"),
                    ):
                        if st_side.get(src_k) is not None:
                            e[dst_k] = st_side[src_k]
                    ik_only[str(side)] = e
            if ik_only:
                arm_residuals = ik_only

        return ee_res_vec, ee_res_norm, ee_ori_res, q_res_norm, arm_residuals
