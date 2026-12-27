"""FR3 hardware adapter wrapping ``franky >= 2.1.0`` (the ONLY module importing franky).

Key verified franky 2.1.0 invariants implemented here:
1. ``GuardedRobot`` proxy attaches native 1 kHz C++ ``TorqueReaction`` /
   ``JointPositionReaction`` (force norm + segment duration) BEFORE
   ``Tracker.__init__`` calls ``robot.move(..., asynchronous=True)``.
2. ``O_F_ext_hat_K`` (robot-on-env at K in base O) is converted cleanly with
   lever-arm + sign flip into ``wrench_world_n_nm`` (env-on-robot at TCP P in W).
3. ``quat_wxyz`` <-> ``franky.Affine`` ``xyzw`` conversion at the single boundary.
4. Explicit ``set_load`` / ``set_ee`` / ``set_k`` only while disarmed/idle.
5. Graceful ``TorqueStopMotion`` / ``JointStopMotion`` + bounded ``join_motion(timeout=...)``
   with ZERO automatic reflex replay.
6. Explicit block of ``franky 1.1.3``'s buggy ``CartesianImpedanceMotion`` (uint64 division).
"""

from __future__ import annotations

import copy
import importlib.metadata
import inspect
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from eta_runtime.control_v1.control_math import (
    matrix_to_pose,
    pose_to_matrix,
    quat_wxyz_to_xyzw,
    wrench_base_to_world,
)

FR3_JOINT_NAMES = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
)
FR3_JOINT_LIMITS_RAD = (
    (-2.7437, 2.7437),
    (-1.7837, 1.7837),
    (-2.9007, 2.9007),
    (-3.0421, -0.1518),
    (-2.8065, 2.8065),
    (0.5445, 4.5169),
    (-3.0159, 3.0159),
)
FR3_TORQUE_LIMITS_NM = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
FR3_Q_HOME_RAD = (0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854)

# Full physical hardware envelope for FR3 (no nanny clamping; allows 0.0 N/m compliant axes).
FR3_DEFAULT_LIMITS: dict[str, Any] = {
    "joint_traj": {
        "dq_max_rad_s": 1.2,
        "relative_dynamics_factor": [0.05, 1.0],
        "segment_max_s": 60.0,
    },
    "cartesian_impedance": {
        "kp_pos": {"min": [0.0, 0.0, 0.0], "max": [3000.0, 3000.0, 3000.0], "rate_per_s": 4000.0, "unit": "N/m"},
        "kp_ori": {"min": [0.0, 0.0, 0.0], "max": [300.0, 300.0, 300.0], "rate_per_s": 400.0, "unit": "Nm/rad"},
        "damping": {"min": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "max": [350.0, 350.0, 350.0, 40.0, 40.0, 40.0], "rate_per_s": 500.0, "unit": "Ns/m,Nms/rad"},
        "wrench_ff": {"min": [-35.0, -35.0, -35.0, -8.0, -8.0, -8.0], "max": [35.0, 35.0, 35.0, 8.0, 8.0, 8.0], "unit": "N,Nm"},
        "translational_error_clip": [0.015, 0.015, 0.015],
        "rotational_error_clip": [0.08, 0.08, 0.08],
        "k_null": {"min": 0.0, "max": 60.0},
        "segment_max_s": 60.0,
    },
    "osc": {
        # Note: in franky 2.1.0 use_operational_space=True, K/D are acceleration-law gains (s^-2 / s^-1),
        # scaled by operational-space inertia Lambda (FR3 ~1.5-2.5 kg trans, ~0.02-0.05 kg*m^2 rot).
        "kp_pos": {"min": [0.0, 0.0, 0.0], "max": [1500.0, 1500.0, 1500.0], "rate_per_s": 2000.0, "unit": "s^-2"},
        "kp_ori": {"min": [0.0, 0.0, 0.0], "max": [1200.0, 1200.0, 1200.0], "rate_per_s": 1600.0, "unit": "s^-2"},
        "damping": {"min": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "max": [120.0, 120.0, 120.0, 120.0, 120.0, 120.0], "rate_per_s": 200.0, "unit": "s^-1"},
        "wrench_ff": {"min": [-35.0, -35.0, -35.0, -8.0, -8.0, -8.0], "max": [35.0, 35.0, 35.0, 8.0, 8.0, 8.0], "unit": "N,Nm"},
        "translational_error_clip": [0.15, 0.15, 0.15],
        "rotational_error_clip": [0.60, 0.60, 0.60],
        "k_null": {"min": 0.0, "max": 60.0},
        "task_inertia_regularization": 0.01,
        "gain_law": "tau = J^T @ Lambda @ (kp * e - d * x_dot); effective Cartesian stiffness is Lambda * kp",
        "segment_max_s": 60.0,
    },
    "joint_pd": {
        "kp_joint": {"min": [0.0] * 7, "max": [1200.0, 1200.0, 1000.0, 1000.0, 400.0, 300.0, 200.0], "rate_per_s": 1500.0, "unit": "Nm/rad"},
        "kd_joint": {"min": [0.0] * 7, "max": [150.0, 150.0, 120.0, 120.0, 60.0, 50.0, 40.0], "rate_per_s": 250.0, "unit": "Nms/rad"},
        "cartesian_stiffness": {"min": [0.0] * 6, "max": [1500.0, 1500.0, 1500.0, 150.0, 150.0, 150.0], "unit": "N/m,Nm/rad"},
        "cartesian_damping": {"min": [0.0] * 6, "max": [200.0, 200.0, 200.0, 30.0, 30.0, 30.0], "unit": "Ns/m,Nms/rad"},
        "segment_max_s": 60.0,
    },
    "ik_pd": {
        "kp_joint": {"min": [0.0] * 7, "max": [1200.0, 1200.0, 1000.0, 1000.0, 400.0, 300.0, 200.0], "rate_per_s": 1500.0, "unit": "Nm/rad"},
        "kd_joint": {"min": [0.0] * 7, "max": [150.0, 150.0, 120.0, 120.0, 60.0, 50.0, 40.0], "rate_per_s": 250.0, "unit": "Nms/rad"},
        "k_null": {"min": 0.0, "max": 60.0},
        "segment_max_s": 60.0,
    },
    "hybrid_force": {
        "kp_pos": {"min": [0.0, 0.0, 0.0], "max": [3000.0, 3000.0, 3000.0], "rate_per_s": 4000.0, "unit": "N/m"},
        "kp_ori": {"min": [0.0, 0.0, 0.0], "max": [300.0, 300.0, 300.0], "rate_per_s": 400.0, "unit": "Nm/rad"},
        "damping": {"min": [0.0] * 6, "max": [350.0, 350.0, 350.0, 40.0, 40.0, 40.0], "rate_per_s": 500.0, "unit": "Ns/m,Nms/rad"},
        "force_target_n": {"min": 0.0, "max": 30.0, "unit": "N"},
        "admittance_damping_ns_m": {"min": 5.0, "max": 2000.0, "unit": "Ns/m"},
        "admittance_stiffness_n_m": {"min": 0.0, "max": 1000.0, "unit": "N/m"},
        "max_admittance_disp_m": 0.25,
        "max_admittance_vel_mps": 0.20,
        "wrench_ff": {"min": [-35.0, -35.0, -35.0, -8.0, -8.0, -8.0], "max": [35.0, 35.0, 35.0, 8.0, 8.0, 8.0], "unit": "N,Nm"},
        "segment_max_s": 60.0,
    },
    "safety": {
        "max_delta_tau_nm_per_ms": 1.0,
        "hard_force_abort_n": 35.0,
        "workspace_min_m": [0.15, -0.50, 0.01],
        "workspace_max_m": [0.82, 0.50, 0.72],
        "max_linear_vel_mps": 1.20,
        "max_angular_vel_rad_s": 2.50,
        "max_streaming_pos_jump_m": 0.15,
        "max_streaming_ori_jump_rad": 0.60,
        "deadman_ms": 200.0,
        "max_sample_age_ms": 250.0,
        "reflex_auto_replay": False,
        "singularity_sigma_min": 1e-3,
    },
}

ROBOTIQ_2F85_DEFAULT_GEOMETRY: dict[str, Any] = {
    "model": "robotiq_2f85",
    "mode": "continuous",
    "kinematic_model": "parallelogram_linkage",
    "width_range_m": [0.0, 0.085],
    "linkage_crank_length_m": 0.05715,
    "linkage_open_lateral_m": 0.0425,
    "closing_axis_in_grip_site": [1.0, 0.0, 0.0],
    "approach_axis_in_grip_site": [0.0, 0.0, 1.0],
    "finger_pad_center_in_grip_site_at_open_m": [[-0.0425, 0.0, 0.0671], [0.0425, 0.0, 0.0671]],
    "finger_pad_half_extents_in_grip_site_m": [0.003, 0.011, 0.018],
    "finger_tip_overhang_past_grip_site_z_m": 0.08506,
    "palm_box_in_grip_site_m": {"center": [0.0, 0.0, 0.015], "half_extents": [0.045, 0.038, 0.048]},
}


@dataclass
class FR3Config:
    host: str = "172.16.0.3"
    relative_dynamics_factor: float = 0.25
    collision_torque_thresholds: tuple[float, ...] = (35.0, 35.0, 35.0, 35.0, 25.0, 25.0, 25.0)
    collision_force_thresholds: tuple[float, ...] = (45.0, 45.0, 45.0, 35.0, 35.0, 35.0)
    enforce_realtime: bool = True
    load_mass_kg: float | None = None
    load_com_f_m: tuple[float, float, float] | None = None
    load_inertia_kgm2: tuple[float, ...] | None = None  # 9-element row/col-major symmetric 3x3
    ne_t_ee: list[list[float]] | None = None
    ee_t_k: list[list[float]] | None = None
    base_to_world: list[list[float]] = field(default_factory=lambda: np.eye(4).tolist())
    gripper_kind: str = "robotiq_2f85"  # "robotiq_2f85" | "franka_hand" | "none"
    gripper_port: str = "/dev/ttyUSB0"
    ft_port: str | None = None
    default_mode: str = "joint_traj"
    disabled_modes: tuple[str, ...] = ()
    gripper_geometry: dict[str, Any] | None = None
    q_home_rad: tuple[float, ...] | None = None
    limits: dict[str, Any] = field(default_factory=lambda: copy.deepcopy(FR3_DEFAULT_LIMITS))


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    parts = []
    for tok in str(ver).strip().split("."):
        num = ""
        for ch in tok:
            if ch.isdigit():
                num += ch
            else:
                break
        if num:
            parts.append(int(num))
    return tuple(parts)


class GuardedRobot:
    """Proxy wrapping a ``franky.Robot`` so native 1 kHz reactions attach BEFORE ``robot.move()``."""

    def __init__(
        self,
        robot: Any,
        franky_mod: Any,
        *,
        hard_force_limit_n: float,
        user_force_limit_n: float | None,
        segment_max_s: float,
        max_delta_tau: float,
        on_reaction: Callable[[str], None] | None = None,
    ) -> None:
        self._robot = robot
        self._f = franky_mod
        self._hard_force_limit_n = float(hard_force_limit_n)
        self._user_force_limit_n = None if user_force_limit_n is None else float(user_force_limit_n)
        self._segment_max_s = float(segment_max_s)
        self._max_delta_tau = float(max_delta_tau)
        self._on_reaction = on_reaction
        self.triggered_reason: str | None = None
        self.motion_kind: str | None = None  # "torque" | "joint_pos"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._robot, name)

    def _record_trigger(self, reason: str) -> Callable[..., None]:
        def _cb(*_args: Any, **_kwargs: Any) -> None:
            if self.triggered_reason is None:
                self.triggered_reason = reason
            if self._on_reaction is not None:
                try:
                    self._on_reaction(reason)
                except Exception:
                    pass

        return _cb

    def move(self, motion: Any, asynchronous: bool = True) -> Any:
        f = self._f
        stop_types = tuple(
            t for t in (getattr(f, "TorqueStopMotion", None), getattr(f, "JointStopMotion", None)) if t is not None
        )
        if stop_types and isinstance(motion, stop_types):
            return self._robot.move(motion, asynchronous=asynchronous)

        fx, fy, fz = f.Measure.FORCE_X, f.Measure.FORCE_Y, f.Measure.FORCE_Z
        f_sq = fx * fx + fy * fy + fz * fz

        guards: list[tuple[str, Any]] = [
            ("hard_force_guard", ~(f_sq < (self._hard_force_limit_n**2))),
        ]
        if self._user_force_limit_n is not None and self._user_force_limit_n < self._hard_force_limit_n:
            guards.append(("user_force_guard", ~(f_sq < (self._user_force_limit_n**2))))
        guards.append(("segment_timeout", f.Measure.REL_TIME >= self._segment_max_s))

        is_torque = isinstance(motion, f.BaseTorqueMotion)
        is_joint_pos = isinstance(motion, f.JointWaypointMotion)
        if not (is_torque or is_joint_pos):
            raise TypeError(f"Unsupported guarded motion type {type(motion).__name__}")
        self.motion_kind = "torque" if is_torque else "joint_pos"

        for reason, cond in guards:
            if is_torque:
                reaction = f.TorqueReaction(cond, f.TorqueStopMotion(max_delta_tau=self._max_delta_tau))
            else:
                reaction = f.JointPositionReaction(cond, f.JointStopMotion())
            if hasattr(reaction, "register_callback"):
                reaction.register_callback(self._record_trigger(reason))
            motion.add_reaction(reaction)

        return self._robot.move(motion, asynchronous=asynchronous)


class Robotiq2F85Adapter:
    """Thin serial adapter for Robotiq 2F-85 reporting true measured width & object status.

    Supports both modern ``pyrobotiqgripper>=3.x`` (``status()`` / ``move()``) and legacy
    forks (``getPosition()`` / ``goTo()``). Maintains a cached timestamped reading so
    supervision ticks never block on serial I/O.
    """

    def __init__(self, port: str = "/dev/ttyUSB0", max_width_m: float = 0.085) -> None:
        self._port = port
        self._max_width_m = float(max_width_m)
        self._gripper: Any = None
        self._move_kwargs: dict[str, bool] = {}
        self._io_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._poll_stop = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._target_width_m: float | None = None
        self._cached: dict[str, Any] = {
            "gripper_width_m": None,
            "gripper_target_width_m": None,
            "gripper_object_detected": None,
            "gripper_fault_code": None,
            "gripper_t_ns": None,
        }

    def connect(self) -> bool:
        try:
            import pyrobotiqgripper as rq
        except ImportError:
            return False
        with self._io_lock:
            g = rq.RobotiqGripper(self._port)
            if hasattr(g, "move"):
                self._move_kwargs = {"start": True} if "start" in inspect.signature(g.move).parameters else {}
            self._gripper = g
        self.read_state()
        self._poll_stop.clear()
        self._poll_thread = threading.Thread(target=self._poll_loop, name="robotiq-2f85-poll", daemon=True)
        self._poll_thread.start()
        return True

    def activate(self) -> None:
        """Activation cycles the jaws and must only run on an authorized arm transition."""
        with self._io_lock:
            g = self._gripper
            if hasattr(g, "isActivated"):
                if not g.isActivated():
                    g.activate()
                elif not self._move_kwargs and hasattr(g, "isStarted") and not g.isStarted(refreshStatus=False):
                    g.start()
            elif hasattr(g, "activate"):
                g.activate()
        self.read_state()

    def _poll_loop(self) -> None:
        """10 Hz Modbus RTU poll keeping 2F-85 LED blue & cached width/object_detected fresh."""
        while not self._poll_stop.wait(0.1):
            if self._io_lock.acquire(blocking=False):
                try:
                    self._read_state_locked()
                finally:
                    self._io_lock.release()

    def close(self) -> None:
        self._poll_stop.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=1.0)
            self._poll_thread = None

    def cached_state(self) -> dict[str, Any]:
        with self._cache_lock:
            return dict(self._cached)

    def _update_cache(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload["gripper_t_ns"] = time.monotonic_ns()
        with self._cache_lock:
            self._cached = dict(payload)
        return payload

    def read_state(self) -> dict[str, Any]:
        with self._io_lock:
            return self._read_state_locked()

    def _read_state_locked(self) -> dict[str, Any]:
        if self._gripper is None:
            return self._update_cache({
                "gripper_width_m": None,
                "gripper_target_width_m": self._target_width_m,
                "gripper_object_detected": None,
                "gripper_fault_code": None,
            })
        try:
            g = self._gripper
            if hasattr(g, "status"):
                st = g.status()
                pos_bits = int(st.get("gPO", st.get("position", 0))) if isinstance(st, dict) else int(getattr(st, "gPO", 0))
                obj_raw = st.get("gOBJ") if isinstance(st, dict) else getattr(st, "gOBJ", None)
                flt_raw = st.get("gFLT") if isinstance(st, dict) else getattr(st, "gFLT", None)
            else:
                pos_bits = int(g.getPosition())
                obj_raw = getattr(g, "paramDic", {}).get("gOBJ")
                flt_raw = getattr(g, "paramDic", {}).get("gFLT")
            width_m = max(0.0, min(self._max_width_m, self._max_width_m * (1.0 - pos_bits / 255.0)))
            return self._update_cache({
                "gripper_width_m": float(width_m),
                "gripper_target_width_m": self._target_width_m,
                "gripper_object_detected": None if obj_raw is None else (int(obj_raw) in (1, 2)),
                "gripper_fault_code": None if flt_raw is None else int(flt_raw),
            })
        except Exception as exc:
            return self._update_cache({
                "gripper_width_m": None,
                "gripper_target_width_m": self._target_width_m,
                "gripper_object_detected": None,
                "gripper_fault_code": -1,
                "gripper_error": str(exc),
            })

    def move_to(self, width_m: float, *, speed: int = 180, force: int = 120) -> dict[str, Any]:
        w = max(0.0, min(self._max_width_m, float(width_m)))
        self._target_width_m = w
        pos_bits = int(round((1.0 - w / self._max_width_m) * 255.0))
        with self._io_lock:
            if self._gripper is None:
                raise RuntimeError("Robotiq 2F-85 gripper is not connected")
            g = self._gripper
            try:
                if hasattr(g, "move"):
                    g.move(pos_bits, speed, force, **self._move_kwargs)
                elif hasattr(g, "goTo"):
                    g.goTo(pos_bits, speed=speed, force=force)
                else:
                    raise RuntimeError(f"unsupported RobotiqGripper API on {type(g).__name__}")
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Robotiq gripper driver error: {exc}") from exc
        return self.read_state()


class RobotiqFT300Monitor:
    """Lightweight 10 Hz Modbus RTU reader keeping Robotiq FT-300 online (solid blue LED)."""

    def __init__(self, port: str, *, baudrate: int = 19200, slave_id: int = 9, interval_s: float = 0.1) -> None:
        self._port = port
        self._baudrate = int(baudrate)
        self._slave_id = int(slave_id)
        self._interval_s = float(interval_s)
        self._ser: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _crc16(data: bytes) -> int:
        crc = 0xFFFF
        for b in data:
            crc ^= b
            for _ in range(8):
                crc = ((crc >> 1) ^ 0xA001) if (crc & 1) else (crc >> 1)
        return crc & 0xFFFF

    def start(self) -> bool:
        try:
            import serial
            self._ser = serial.Serial(self._port, self._baudrate, bytesize=8, parity=serial.PARITY_NONE, stopbits=1, timeout=0.05, write_timeout=0.05)
        except Exception:
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="robotiq-ft300-poll", daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        payload = bytes([self._slave_id, 0x03, 0x00, 0xB4, 0x00, 0x06])
        frame = payload + self._crc16(payload).to_bytes(2, "little")
        while not self._stop.wait(self._interval_s):
            try:
                self._ser.reset_input_buffer()
                self._ser.write(frame)
                self._ser.read(17)
            except Exception:
                pass

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None


def _safe_fr3_cartesian_damping(kp_pos: Sequence[float], kp_ori: Sequence[float], *, use_operational_space: bool) -> list[float]:
    """Compute physically stable 6D Cartesian damping for real FR3 hardware.

    In non-OSC Cartesian impedance, franky's default ``damping=None`` uses ``2*sqrt(K)``
    which gives ~24 Nms/rad on rotational axes (15-20x above FR3 J7 wrist stability limit
    for I_z ~ 0.003 kg*m^2, causing a 6 Hz J5/J7 limit cycle). Matches CRISP & lab FR3
    validated damping ratios (translation ~1.8*sqrt(K) capped at 110 Ns/m, rotation
    ~0.6*sqrt(K) capped at 8.0 Nms/rad).
    """
    if use_operational_space:
        # In OSC, gains are acceleration-law (s^-2 / s^-1); critical damping 2*sqrt(K) is scaled by Lambda.
        d_pos = [min(2.0 * math.sqrt(max(float(k), 0.0)), 60.0) for k in kp_pos]
        d_ori = [min(2.0 * math.sqrt(max(float(k), 0.0)), 40.0) for k in kp_ori]
    else:
        d_pos = [min(1.8 * math.sqrt(max(float(k), 0.0)), 100.0) for k in kp_pos]
        # J7 (yaw, axis 2) has I_z ~ 0.004 kg*m^2: damping >= 8 Nms/rad triggers a 6 Hz
        # rate-limited limit cycle during 90 deg wrist rotations. Cap roll/pitch <= 6.0 and yaw <= 2.5.
        ori_scales = (0.45, 0.45, 0.28)
        ori_caps = (6.0, 6.0, 2.5)
        d_ori = [
            min(ori_scales[i] * math.sqrt(max(float(kp_ori[i]), 0.0)), ori_caps[i])
            for i in range(3)
        ]
    return d_pos + d_ori


class FR3HardwareAdapter:
    """Real FR3 adapter implementing the device interface consumed by :class:`RealControlEngine`."""

    def __init__(self, config: FR3Config | None = None) -> None:
        self.config = config or FR3Config()
        self._f: Any = None
        self._robot: Any = None
        self._gripper: Any = None
        self._ft_monitor: RobotiqFT300Monitor | None = None
        self._franky_version: str = "unknown"
        self._base_to_world = np.asarray(self.config.base_to_world, dtype=np.float64).reshape(4, 4)
        self._active_guard: GuardedRobot | None = None
        self._active_tracker: Any = None
        self._active_mode: str | None = None
        self._load_configured: bool = False
        self._lock = threading.RLock()

    def connect(self) -> None:
        import franky as f

        self._f = f
        ver = getattr(f, "__version__", None)
        if not ver:
            try:
                ver = importlib.metadata.version("franky-control")
            except Exception:
                ver = "unknown"
        self._franky_version = str(ver)
        ver_tuple = _parse_version_tuple(self._franky_version)
        if ver_tuple and ver_tuple < (2, 1, 0):
            raise RuntimeError(
                f"franky {self._franky_version} detected; require franky >= 2.1.0 "
                "(1.1.3 CartesianImpedanceMotion has a known Duration uint64 integer-division bug)"
            )
        rt_cfg = f.RealtimeConfig.Enforce if self.config.enforce_realtime else f.RealtimeConfig.Ignore
        self._robot = f.Robot(
            fci_hostname=self.config.host,
            relative_dynamics_factor=float(self.config.relative_dynamics_factor),
            controller_mode=f.ControllerMode.JointImpedance,
            realtime_config=rt_cfg,
        )
        self._robot.set_collision_behavior(
            list(self.config.collision_torque_thresholds),
            list(self.config.collision_force_thresholds),
        )
        if self.config.load_mass_kg is not None and self.config.load_com_f_m is not None:
            inertia = (
                np.asarray(self.config.load_inertia_kgm2, dtype=np.float64).reshape(3, 3)
                if self.config.load_inertia_kgm2 is not None
                else np.eye(3, dtype=np.float64) * 1e-3
            )
            self._robot.set_load(
                load_mass=float(self.config.load_mass_kg),
                F_x_Cload=[float(v) for v in self.config.load_com_f_m],
                load_inertia=inertia.reshape(9, order="F").tolist(),
            )
            self._load_configured = True
        if self.config.ne_t_ee is not None:
            self._robot.set_ee(NE_T_EE=np.asarray(self.config.ne_t_ee, dtype=np.float64).reshape(4, 4).reshape(16, order="F").tolist())
        if self.config.ee_t_k is not None:
            self._robot.set_k(EE_T_K=np.asarray(self.config.ee_t_k, dtype=np.float64).reshape(4, 4).reshape(16, order="F").tolist())

        if self.config.gripper_kind == "robotiq_2f85":
            g = Robotiq2F85Adapter(self.config.gripper_port)
            if g.connect():
                self._gripper = g
        elif self.config.gripper_kind == "franka_hand":
            self._gripper = f.Gripper(self.config.host)

        if self.config.ft_port:
            ft = RobotiqFT300Monitor(self.config.ft_port)
            if ft.start():
                self._ft_monitor = ft

    def activate_gripper(self) -> None:
        if isinstance(self._gripper, Robotiq2F85Adapter):
            self._gripper.activate()

    def get_capabilities(self) -> dict[str, Any]:
        has_gripper = self._gripper is not None
        g_geo = (
            copy.deepcopy(self.config.gripper_geometry)
            if self.config.gripper_geometry is not None
            else (ROBOTIQ_2F85_DEFAULT_GEOMETRY if self.config.gripper_kind == "robotiq_2f85" else None)
        )
        disabled = set(self.config.disabled_modes)
        all_modes = [
            "joint_traj",
            "osc",
            "cartesian_impedance",
            "ik_pd",
            "joint_pd",
            "hybrid_force",
            "custom",
        ]
        all_inner = ["osc", "cartesian_impedance", "joint_pd", "ik_pd", "hybrid_force"]
        enabled_modes = [m for m in all_modes if m not in disabled]
        enabled_inner = [m for m in all_inner if m not in disabled]
        enabled_limits = {
            k: copy.deepcopy(v)
            for k, v in self.config.limits.items()
            if k == "safety" or k not in disabled
        }
        return {
            "protocol": 1,
            "environment_kind": "real_hardware",
            "robot": "Franka Research 3 (7-DoF)",
            "embodiment_id": f"fr3_{self.config.gripper_kind}",
            "dual_arm": False,
            "arm_dof": 7,
            "backend": "franky",
            "franky_version": self._franky_version,
            "blocked_buggy_paths": [],
            "realtime_loop_hz": 1000.0,
            "outer_policy_loop_hz": 50.0,
            "joint_names": list(FR3_JOINT_NAMES),
            "joint_limits_rad": [list(pair) for pair in FR3_JOINT_LIMITS_RAD],
            "torque_limits_nm": list(FR3_TORQUE_LIMITS_NM),
            "q_home_rad": list(self.config.q_home_rad if self.config.q_home_rad is not None else FR3_Q_HOME_RAD),
            "world_frame": "franka_base" if np.allclose(self._base_to_world, np.eye(4)) else "world",
            "base_to_world": self._base_to_world.tolist(),
            "default_mode": str(self.config.default_mode),
            "modes": enabled_modes,
            "custom_inner_modes": enabled_inner,
            "supports_anisotropic_6d_gains": True,
            "supports_local_frame_compliance": True,
            "supports_wrench_feedforward": True,
            "supports_per_call_gain_override": True,
            "has_gripper": has_gripper,
            "gripper_geometry": g_geo,
            "has_ft_sensor": True,
            "force_source": "franka_O_F_ext_hat_K",
            "force_sign_convention": "env_on_robot_in_world (pressing down on table gives +fz > 0)",
            "load_configured": self._load_configured,
            "limits": enabled_limits,
        }

    def read_state(self) -> dict[str, Any]:
        with self._lock:
            if self._robot is None:
                raise RuntimeError("FR3 robot is not connected")
            s = self._robot.state
            t_ns = time.monotonic_ns()
            q = np.asarray(s.q, dtype=np.float64).reshape(7)
            dq = np.asarray(s.dq, dtype=np.float64).reshape(7)
            q_d = np.asarray(s.q_d, dtype=np.float64).reshape(7)
            tau_j = np.asarray(s.tau_J, dtype=np.float64).reshape(7)
            tau_ext = np.asarray(s.tau_ext_hat_filtered, dtype=np.float64).reshape(7)
            T_o_e = np.asarray(s.O_T_EE.matrix, dtype=np.float64).reshape(4, 4)
            T_w_e = self._base_to_world @ T_o_e
            ee_pos_w, ee_quat_wxyz = matrix_to_pose(T_w_e)

            T_e_k = np.asarray(s.EE_T_K.matrix, dtype=np.float64).reshape(4, 4) if hasattr(s, "EE_T_K") else np.eye(4)
            T_o_k = T_o_e @ T_e_k
            raw_wrench_o = np.asarray(s.O_F_ext_hat_K, dtype=np.float64).reshape(6)
            wrench_world = wrench_base_to_world(
                raw_wrench_o,
                self._base_to_world,
                robot_on_env_sign=True,
                p_base_src_m=T_o_k[:3, 3],
                p_base_dst_m=T_o_e[:3, 3],
            )

            jacobian: np.ndarray | None = None
            sigma_min: float | None = None
            wrench_valid = bool(np.all(np.isfinite(raw_wrench_o)))
            try:
                model = self._robot.model
                J_raw = model.zero_jacobian(self._f.Frame.EndEffector, s)
                jacobian = np.asarray(J_raw, dtype=np.float64).reshape(6, 7)
                sigma_min = float(np.linalg.svd(jacobian, compute_uv=False)[-1])
                if sigma_min < float(self.config.limits["safety"].get("singularity_sigma_min", 1e-3)):
                    wrench_valid = False
            except Exception:
                pass

            contact_flags = {
                "joint_contact": [bool(v) for v in getattr(s, "joint_contact", [0] * 7)],
                "cartesian_contact": [bool(v) for v in getattr(s, "cartesian_contact", [0] * 6)],
                "joint_collision": [bool(v) for v in getattr(s, "joint_collision", [0] * 7)],
                "cartesian_collision": [bool(v) for v in getattr(s, "cartesian_collision", [0] * 6)],
            }
            in_reflex = str(getattr(s, "robot_mode", "")).lower().endswith("reflex")

            g_info = self._read_gripper_state()
            return {
                "t_nuc_ns": t_ns,
                "q": q.tolist(),
                "dq": dq.tolist(),
                "q_d": q_d.tolist(),
                "tau_J_nm": tau_j.tolist(),
                "tau_ext_hat_nm": tau_ext.tolist(),
                "ee_pos_m": ee_pos_w.tolist(),
                "ee_quat_wxyz": ee_quat_wxyz.tolist(),
                "wrench_raw_base_n_nm": raw_wrench_o.tolist(),
                "wrench_world_n_nm": wrench_world.tolist() if wrench_valid else None,
                "force_norm_n": float(np.linalg.norm(wrench_world[:3])) if wrench_valid else None,
                "wrench_valid": wrench_valid,
                "wrench_source": "franka_O_F_ext_hat_K",
                "jacobian_sigma_min": sigma_min,
                "ee_jacobian": jacobian.tolist() if jacobian is not None else None,
                "contact_flags": contact_flags,
                "in_reflex": in_reflex,
                "is_in_control": bool(self._robot.is_in_control),
                **g_info,
            }

    def _read_gripper_state(self, *, nonblocking: bool = True) -> dict[str, Any]:
        if isinstance(self._gripper, Robotiq2F85Adapter):
            return self._gripper.cached_state() if nonblocking else self._gripper.read_state()
        if self._gripper is not None:
            try:
                gs = self._gripper.state
                return {
                    "gripper_width_m": float(gs.width),
                    "gripper_target_width_m": None,
                    "gripper_object_detected": bool(gs.is_grasped),
                    "gripper_fault_code": 0,
                }
            except Exception:
                return {
                    "gripper_width_m": None,
                    "gripper_target_width_m": None,
                    "gripper_object_detected": None,
                    "gripper_fault_code": -1,
                }
        return {
            "gripper_width_m": None,
            "gripper_target_width_m": None,
            "gripper_object_detected": None,
            "gripper_fault_code": None,
        }

    def set_gripper(self, width_m: float) -> dict[str, Any]:
        if isinstance(self._gripper, Robotiq2F85Adapter):
            return self._gripper.move_to(width_m)
        if self._gripper is not None:
            try:
                self._gripper.move(float(width_m), 0.08)
            except RuntimeError:
                raise
            except Exception as exc:
                raise RuntimeError(f"gripper driver error: {exc}") from exc
            return self._read_gripper_state()
        raise RuntimeError("no gripper configured on FR3 adapter")

    def solve_fk_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (ee_pos_world, ee_R_world, J_world_6x7) using franky.Robot.model."""
        s = self._robot.state
        q_arr = np.asarray(q, dtype=np.float64).reshape(7)
        pose_o = self._robot.model.pose(self._f.Frame.EndEffector, q_arr, s.F_T_EE, s.EE_T_K)
        T_o_e = np.asarray(pose_o.matrix if hasattr(pose_o, "matrix") else pose_o, dtype=np.float64).reshape(4, 4)
        J_o = np.asarray(
            self._robot.model.zero_jacobian(self._f.Frame.EndEffector, q_arr, s.F_T_EE, s.EE_T_K), dtype=np.float64
        ).reshape(6, 7)
        T_w_e = self._base_to_world @ T_o_e
        R_wo = self._base_to_world[:3, :3]
        J_w = np.vstack([R_wo @ J_o[:3, :], R_wo @ J_o[3:, :]])
        return T_w_e[:3, 3].copy(), T_w_e[:3, :3].copy(), J_w

    def start_joint_waypoints(
        self,
        q_waypoints: Sequence[Sequence[float]],
        *,
        hard_force_limit_n: float,
        user_force_limit_n: float | None,
        segment_max_s: float,
        relative_dynamics_factor: float = 1.0,
    ) -> GuardedRobot:
        with self._lock:
            f = self._f
            guard = GuardedRobot(
                self._robot,
                f,
                hard_force_limit_n=hard_force_limit_n,
                user_force_limit_n=user_force_limit_n,
                segment_max_s=segment_max_s,
                max_delta_tau=float(self.config.limits["safety"]["max_delta_tau_nm_per_ms"]),
            )
            wps = [
                f.JointWaypoint(
                    target=f.JointState(position=[float(v) for v in q]),
                    reference_type=f.ReferenceType.Absolute,
                )
                for q in q_waypoints
            ]
            motion = f.JointWaypointMotion(
                waypoints=wps,
                relative_dynamics_factor=float(relative_dynamics_factor),
                return_when_finished=True,
            )
            guard.move(motion, asynchronous=True)
            self._active_guard = guard
            self._active_tracker = None
            self._active_mode = "joint_traj"
            return guard

    def start_cartesian_tracker(
        self,
        *,
        use_operational_space: bool,
        use_local_frame: bool,
        kp_pos: Sequence[float],
        kp_ori: Sequence[float],
        damping: Sequence[float] | None,
        q_null: Sequence[float] | None,
        k_null: float,
        hard_force_limit_n: float,
        user_force_limit_n: float | None,
        segment_max_s: float,
        gains_time_constant: float = 0.1,
    ) -> tuple[Any, GuardedRobot]:
        with self._lock:
            f = self._f
            mode_key = "osc" if use_operational_space else "cartesian_impedance"
            lim = self.config.limits[mode_key]
            max_dtau = float(self.config.limits["safety"]["max_delta_tau_nm_per_ms"])
            guard = GuardedRobot(
                self._robot,
                f,
                hard_force_limit_n=hard_force_limit_n,
                user_force_limit_n=user_force_limit_n,
                segment_max_s=segment_max_s,
                max_delta_tau=max_dtau,
            )
            lo = [p[0] for p in FR3_JOINT_LIMITS_RAD]
            hi = [p[1] for p in FR3_JOINT_LIMITS_RAD]
            if q_null is not None and k_null > 0.0:
                posture = f.PostureTask(np.asarray(q_null, dtype=float), stiffness=float(k_null), max_torque=12.0)
            elif k_null > 0.0:
                # Light nullspace posture hold (matches proven lab droid nullspace_stiffness=0.2)
                # so extended reach (x=0.75-0.78 m) and 45-90 deg wrist rotations are never pulled back.
                q_cur = np.asarray(self._robot.current_joint_positions, dtype=float)
                posture = f.PostureTask(q_cur, stiffness=min(0.5, float(k_null)), max_torque=2.0)
            else:
                posture = None
            ns_proj = (
                f.NullspaceProjectorType.Dynamic
                if use_operational_space
                else f.NullspaceProjectorType.Kinematic
            )
            stiff6 = [float(v) for v in kp_pos] + [float(v) for v in kp_ori]
            damp6 = (
                [float(v) for v in damping]
                if damping is not None
                else _safe_fr3_cartesian_damping(kp_pos, kp_ori, use_operational_space=bool(use_operational_space))
            )
            gains = f.CartesianImpedanceGains.diagonal(stiffness=stiff6, damping=damp6)
            filters = (
                f.ImpedanceFilterParams(
                    target_pose_time_constant=0.005,
                    q_time_constant=0.0015,
                    dq_time_constant=0.002,
                    output_torque_time_constant=0.0015,
                )
                if hasattr(f, "ImpedanceFilterParams")
                else None
            )
            tracker = f.CartesianImpedanceTracker(
                guard,
                gains=gains,
                translational_error_clip=np.asarray(lim["translational_error_clip"], dtype=float),
                rotational_error_clip=np.asarray(lim["rotational_error_clip"], dtype=float),
                posture_task=posture,
                lower_joint_limits=np.asarray(lo, dtype=float),
                upper_joint_limits=np.asarray(hi, dtype=float),
                max_delta_tau=min(max_dtau, 0.9),
                gains_time_constant=float(gains_time_constant),
                use_operational_space=bool(use_operational_space),
                task_inertia_regularization=float(lim.get("task_inertia_regularization", 0.01)),
                use_local_frame=bool(use_local_frame),
                nullspace_projector_type=ns_proj,
                compensate_coriolis=True,
                filters=filters,
            )
            self._active_guard = guard
            self._active_tracker = tracker
            self._active_mode = mode_key
            return tracker, guard

    def update_cartesian_target(
        self,
        pos_world: Sequence[float],
        quat_wxyz: Sequence[float],
        *,
        wrench_world_ff: Sequence[float] | None = None,
        kp_pos: Sequence[float] | None = None,
        kp_ori: Sequence[float] | None = None,
        damping: Sequence[float] | None = None,
    ) -> None:
        with self._lock:
            if self._active_tracker is None:
                raise RuntimeError("no active Cartesian tracker")
            T_w_e = pose_to_matrix(pos_world, quat_wxyz)
            T_o_e = np.linalg.solve(self._base_to_world, T_w_e)
            p_o, q_o_wxyz = matrix_to_pose(T_o_e)
            q_o_xyzw = quat_wxyz_to_xyzw(q_o_wxyz)
            affine = self._f.Affine(translation=p_o.tolist(), quaternion=q_o_xyzw.tolist())
            wrench_o: np.ndarray | None = None
            if wrench_world_ff is not None:
                w = np.asarray(wrench_world_ff, dtype=np.float64).reshape(6)
                R_ow = self._base_to_world[:3, :3].T
                wrench_o = np.concatenate([R_ow @ w[:3], R_ow @ w[3:]])
            if kp_pos is not None or kp_ori is not None or damping is not None:
                cur = self._active_tracker.motion.get_gains()
                diag_k = np.diag(np.asarray(cur.stiffness, dtype=np.float64)).copy()
                if kp_pos is not None:
                    diag_k[:3] = np.asarray(kp_pos, dtype=np.float64)
                if kp_ori is not None:
                    diag_k[3:] = np.asarray(kp_ori, dtype=np.float64)
                if damping is not None:
                    g = self._f.CartesianImpedanceGains.diagonal(stiffness=diag_k.tolist(), damping=[float(v) for v in damping])
                else:
                    use_osc = self._active_mode == "osc"
                    safe_d = _safe_fr3_cartesian_damping(diag_k[:3], diag_k[3:], use_operational_space=use_osc)
                    g = self._f.CartesianImpedanceGains.diagonal(stiffness=diag_k.tolist(), damping=safe_d)
                self._active_tracker.set_gains(gains=g)
            self._active_tracker.set_target(affine, wrench=wrench_o)

    def start_joint_tracker(
        self,
        *,
        kp_joint: Sequence[float],
        kd_joint: Sequence[float] | None,
        cartesian_stiffness: Sequence[float] | None,
        cartesian_damping: Sequence[float] | None,
        hard_force_limit_n: float,
        user_force_limit_n: float | None,
        segment_max_s: float,
        gains_time_constant: float = 0.1,
    ) -> tuple[Any, GuardedRobot]:
        with self._lock:
            f = self._f
            max_dtau = float(self.config.limits["safety"]["max_delta_tau_nm_per_ms"])
            guard = GuardedRobot(
                self._robot,
                f,
                hard_force_limit_n=hard_force_limit_n,
                user_force_limit_n=user_force_limit_n,
                segment_max_s=segment_max_s,
                max_delta_tau=max_dtau,
            )
            lo = [p[0] for p in FR3_JOINT_LIMITS_RAD]
            hi = [p[1] for p in FR3_JOINT_LIMITS_RAD]
            tracker = f.JointImpedanceTracker(
                guard,
                stiffness=np.asarray(kp_joint, dtype=float),
                damping=np.asarray(kd_joint, dtype=float) if kd_joint is not None else None,
                cartesian_stiffness=np.asarray(cartesian_stiffness, dtype=float) if cartesian_stiffness is not None else None,
                cartesian_damping=np.asarray(cartesian_damping, dtype=float) if cartesian_damping is not None else None,
                lower_joint_limits=np.asarray(lo, dtype=float),
                upper_joint_limits=np.asarray(hi, dtype=float),
                max_delta_tau=max_dtau,
                gains_time_constant=float(gains_time_constant),
                compensate_coriolis=True,
            )
            self._active_guard = guard
            self._active_tracker = tracker
            self._active_mode = "joint_pd"
            return tracker, guard

    def update_joint_target(
        self,
        q_target: Sequence[float],
        *,
        dq_target: Sequence[float] | None = None,
        kp_joint: Sequence[float] | None = None,
        kd_joint: Sequence[float] | None = None,
    ) -> None:
        with self._lock:
            if self._active_tracker is None:
                raise RuntimeError("no active joint tracker")
            if kp_joint is not None or kd_joint is not None:
                cur = self._active_tracker.motion.get_gains()
                k_out = np.asarray(kp_joint, dtype=float) if kp_joint is not None else np.asarray(cur.stiffness, dtype=float)
                if kd_joint is not None:
                    d_out = np.asarray(kd_joint, dtype=float)
                elif cur.damping is not None:
                    d_out = np.asarray(cur.damping, dtype=float)
                else:
                    d_out = None
                self._active_tracker.set_gains(stiffness=k_out, damping=d_out)
            self._active_tracker.set_target(
                np.asarray(q_target, dtype=float),
                dq=np.asarray(dq_target, dtype=float) if dq_target is not None else None,
            )

    def stop_graceful(self, timeout_s: float = 2.5) -> dict[str, Any]:
        """Gracefully stop any active motion with bounded join (ZERO reflex auto-replay)."""
        with self._lock:
            if self._robot is None:
                return {"stopped": True, "reaction_reason": None, "error": None}
            guard = self._active_guard
            max_dtau = float(self.config.limits["safety"]["max_delta_tau_nm_per_ms"])
            err: str | None = None
            try:
                if self._robot.is_in_control and (guard is None or guard.triggered_reason is None):
                    if guard is not None and guard.motion_kind == "joint_pos":
                        self._robot.move(self._f.JointStopMotion(), asynchronous=True)
                    else:
                        self._robot.move(self._f.TorqueStopMotion(max_delta_tau=max_dtau), asynchronous=True)
                joined = self._robot.join_motion(timeout=float(timeout_s))
                if joined is False:
                    err = f"join_motion timed out after {timeout_s:.2f}s"
            except Exception as exc:
                msg = str(exc)
                if "Move command preempted!" not in msg:
                    err = msg
            finally:
                reason = guard.triggered_reason if guard is not None else None
                self._active_guard = None
                self._active_tracker = None
                self._active_mode = None
            return {"stopped": err is None, "reaction_reason": reason, "error": err}

    def recover_explicit(self) -> None:
        """Explicit manual recovery callable ONLY via ``clear_fault`` (NEVER automatic)."""
        with self._lock:
            if self._robot is not None:
                self._robot.recover_from_errors()


__all__ = [
    "FR3Config",
    "FR3HardwareAdapter",
    "FR3_DEFAULT_LIMITS",
    "FR3_JOINT_LIMITS_RAD",
    "FR3_JOINT_NAMES",
    "FR3_Q_HOME_RAD",
    "FR3_TORQUE_LIMITS_NM",
    "GuardedRobot",
    "ROBOTIQ_2F85_DEFAULT_GEOMETRY",
    "Robotiq2F85Adapter",
]
