"""Hardware-agnostic NUC real-time supervision & control engine.

Runs with an injectable device adapter and monotonic clock so every mode, gain
slew-rate clamp, workspace check, hybrid force admittance loop, deadman lease
timeout, and fault latch is 100% deterministic in offline unit tests without hardware.
"""

from __future__ import annotations

import copy
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from eta_runtime.control_v1.control_math import (
    _slerp_quat_wxyz,
    nullspace_ik_step,
    orientation_error_world,
    quat_wxyz_to_rot,
)

ALL_REAL_MODES = (
    "joint_traj",
    "osc",
    "cartesian_impedance",
    "ik_pd",
    "joint_pd",
    "hybrid_force",
    "custom",
)


class EngineError(ValueError):
    """Raised when a caller requests an invalid, unsupported, or unsafe configuration."""


def _is_finite_vec(vals: Any, expected_len: int, name: str) -> np.ndarray:
    try:
        arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"{name} must be a numeric sequence of length {expected_len}") from exc
    if arr.size != expected_len or not np.all(np.isfinite(arr)):
        raise EngineError(f"{name} must have {expected_len} finite numbers")
    return arr


def _normalize_quat_wxyz(q: Any, name: str = "quat_wxyz") -> np.ndarray:
    arr = _is_finite_vec(q, 4, name)
    n = float(np.linalg.norm(arr))
    if n < 1e-6:
        raise EngineError(f"{name} norm must be positive")
    arr = arr / n
    return -arr if arr[0] < 0.0 else arr


def _apply_tool_rotvec_to_quat_wxyz(q_wxyz: np.ndarray, rotvec_tool: np.ndarray) -> np.ndarray:
    """Right-multiply unit quaternion ``q_wxyz`` by tool-frame rotation vector ``rotvec_tool`` (rad)."""
    angle = float(np.linalg.norm(rotvec_tool))
    if angle < 1e-9:
        return q_wxyz
    half = 0.5 * angle
    s = math.sin(half) / angle
    aw, ax, ay, az = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    bw, bx, by, bz = math.cos(half), float(rotvec_tool[0]) * s, float(rotvec_tool[1]) * s, float(rotvec_tool[2]) * s
    out = np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )
    n = float(np.linalg.norm(out))
    return (out / n) if n > 1e-12 else q_wxyz


def _parse_force_axis(axis: Any) -> np.ndarray:
    axis_map = {
        "+x": [1.0, 0.0, 0.0],
        "-x": [-1.0, 0.0, 0.0],
        "+y": [0.0, 1.0, 0.0],
        "-y": [0.0, -1.0, 0.0],
        "+z": [0.0, 0.0, 1.0],
        "-z": [0.0, 0.0, -1.0],
    }
    if isinstance(axis, str):
        key = axis.strip().lower()
        if key not in axis_map:
            raise EngineError(f"unknown force_axis {axis!r}; expected +/-x/y/z or 3D unit vector")
        return np.asarray(axis_map[key], dtype=np.float64)
    v = _is_finite_vec(axis, 3, "force_axis")
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise EngineError("force_axis vector norm must be positive")
    return v / n


@dataclass
class ActiveControllerConfig:
    mode: str = "joint_traj"
    kp_pos: list[float] | None = None
    kp_ori: list[float] | None = None
    damping: list[float] | None = None
    use_local_frame: bool = False
    wrench_ff: list[float] | None = None
    kp_joint: list[float] | None = None
    kd_joint: list[float] | None = None
    cartesian_stiffness: list[float] | None = None
    cartesian_damping: list[float] | None = None
    q_null: list[float] | None = None
    k_null: float = 12.0
    force_axis: list[float] | None = None
    force_target_n: float | None = None
    admittance_damping_ns_m: float = 200.0
    admittance_stiffness_n_m: float = 0.0
    inner_mode: str | None = None
    rate_hz: float = 30.0
    relative_dynamics_factor: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {k: copy.deepcopy(v) for k, v in self.__dict__.items() if v is not None}


@dataclass
class SegmentState:
    segment_id: int
    mode: str
    effective_mode: str
    config_snapshot: ActiveControllerConfig
    start_ns: int
    deadline_ns: int
    lease_deadline_ns: int
    stop_conditions: dict[str, Any]
    goal: dict[str, Any]
    pose_waypoints: list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)
    q_waypoints: list[np.ndarray] = field(default_factory=list)
    q_wp_index: int = 0
    last_gains: dict[str, np.ndarray] = field(default_factory=dict)
    pending_hybrid_gains: dict[str, np.ndarray] = field(default_factory=dict)
    last_step_ns: int = 0
    last_stream_ns: int | None = None
    steps_executed: int = 0
    force_peak_n: float | None = None
    force_valid_samples: int = 0
    force_invalid_samples: int = 0
    guard_events: list[str] = field(default_factory=list)
    clamped_fields: list[str] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)
    # Hybrid force / admittance internal state
    admittance_s_m: float = 0.0
    contact_confirmed: bool = False
    contact_anchor_pos: np.ndarray | None = None
    probe_anchor_pos: np.ndarray | None = None
    contact_start_ns: int | None = None
    contact_lost_since_ns: int | None = None
    # Contact-interlocked outer-loop position & orientation integral trim (free-air static-friction compensation)
    integral_pos_trim_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    integral_ori_trim_rad: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    baseline_force_n: float | None = None
    # Active target for streaming / interpolation
    current_pos_target: np.ndarray | None = None
    current_quat_target: np.ndarray | None = None
    current_q_target: np.ndarray | None = None
    current_wrench_ff: np.ndarray | None = None
    # Settled detection after final waypoint in osc / cartesian_impedance
    settled_since_ns: int | None = None
    settled_anchor_pos: np.ndarray | None = None
    settled_anchor_rot: np.ndarray | None = None
    done: bool = False
    stop_trigger: str | None = None
    error: str | None = None

    def expiry_reason(self, now_ns: int) -> str | None:
        if now_ns < self.lease_deadline_ns:
            return None
        return "segment_timeout" if self.lease_deadline_ns == self.deadline_ns else "deadman_timeout"


class RealControlEngine:
    """Deterministic state machine & safety envelope for NUC real-time robot execution.

    States: ``DISARMED -> IDLE -> RUNNING -> STOPPING -> IDLE`` (any hard fault -> ``FAULT``).
    Minimal physical safety envelope only: finite checks, hardware gain bounds (allowing 0.0
    for compliant axes), slew-rate limits, workspace box, deadman timeout, and zero reflex
    auto-replay.
    """

    def __init__(
        self,
        device: Any,
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        armed: bool = False,
    ) -> None:
        self.device = device
        self._clock_ns = clock_ns
        self._caps = copy.deepcopy(device.get_capabilities())
        self._dof = int(self._caps["arm_dof"])
        self._limits = self._caps["limits"]
        self._state_machine = "DISARMED"
        self._fault_reason: str | None = None
        default_mode = str(self._caps.get("default_mode", "joint_traj"))
        self._config = ActiveControllerConfig(mode=default_mode)
        self._config, _ = self._build_validated_config({"mode": default_mode}, base=None, strict_bounds=False)
        self._config_rev = 1
        self._active: SegmentState | None = None
        self._pending_results: list[dict[str, Any]] = []
        self._sample_id = 0
        self._sample_times: dict[int, int] = {}
        self._last_state: dict[str, Any] | None = None
        # Non-blocking single-slot streaming gripper dispatcher so serial I/O never starves deadman!
        self._grip_lock = threading.Lock()
        self._grip_pending: dict[str, tuple[int, float]] = {}
        self._grip_epoch = 0
        self._grip_worker_active = False
        self._grip_idle_evt = threading.Event()
        self._grip_idle_evt.set()
        self._grip_last_error: str | None = None
        if armed:
            self.arm()

    def _cancel_streaming_gripper(self) -> None:
        with self._grip_lock:
            self._grip_epoch += 1
            self._grip_pending.clear()

    def _quiesce_streaming_gripper(self, timeout_s: float = 1.5) -> bool:
        self._cancel_streaming_gripper()
        return self._grip_idle_evt.wait(timeout=timeout_s)

    def _pop_grip_error(self) -> str | None:
        with self._grip_lock:
            err = self._grip_last_error
            self._grip_last_error = None
            return err

    def _dispatch_streaming_gripper(self, key: str, width_m: float) -> None:
        with self._grip_lock:
            self._grip_pending[key] = (self._grip_epoch, float(width_m))
            if self._grip_worker_active:
                return
            self._grip_worker_active = True
            self._grip_idle_evt.clear()

        def _drain() -> None:
            completed_cleanly = False
            try:
                while True:
                    with self._grip_lock:
                        if not self._grip_pending:
                            self._grip_worker_active = False
                            self._grip_idle_evt.set()
                            completed_cleanly = True
                            return
                        cur_epoch = self._grip_epoch
                        items = [(k, ep, w) for k, (ep, w) in self._grip_pending.items()]
                        self._grip_pending.clear()
                    for gkey, ep, w in items:
                        if ep != cur_epoch:
                            continue
                        with self._grip_lock:
                            if ep != self._grip_epoch:
                                continue
                        try:
                            if gkey == "single":
                                if hasattr(self.device, "set_gripper_async"):
                                    self.device.set_gripper_async(w)
                                else:
                                    self.device.set_gripper(w)
                            elif hasattr(self.device, "set_dual_gripper"):
                                self.device.set_dual_gripper(gkey, w)
                            else:
                                self.device.set_gripper(w)
                        except Exception as exc:
                            with self._grip_lock:
                                if self._grip_last_error is None:
                                    self._grip_last_error = f"{type(exc).__name__}: {exc}"
            finally:
                if not completed_cleanly:
                    with self._grip_lock:
                        self._grip_worker_active = False
                        self._grip_idle_evt.set()

        threading.Thread(target=_drain, name="eta-nuc-gripper", daemon=True).start()

    @property
    def machine_state(self) -> str:
        return self._state_machine

    @property
    def fault_reason(self) -> str | None:
        return self._fault_reason

    @property
    def config_rev(self) -> int:
        return self._config_rev

    def get_capabilities(self) -> dict[str, Any]:
        caps = copy.deepcopy(self._caps)
        caps["config_rev"] = self._config_rev
        caps["armed"] = self._state_machine in ("IDLE", "RUNNING", "STOPPING")
        caps["machine_state"] = self._state_machine
        caps["fault"] = self._fault_reason
        caps["active_controller"] = self._config.to_dict()
        return caps

    def arm(self) -> dict[str, Any]:
        if self._state_machine == "FAULT":
            raise EngineError(f"cannot arm while fault latched ({self._fault_reason}); call clear_fault first")
        if self._state_machine == "DISARMED":
            if hasattr(self.device, "activate_gripper"):
                try:
                    self.device.activate_gripper()
                except Exception as exc:
                    raise EngineError(f"gripper activation failed: {exc}") from exc
            self._state_machine = "IDLE"
        return {"machine_state": self._state_machine, "armed": True}

    def disarm(self) -> dict[str, Any]:
        if self._active is not None:
            self.stop_segment(reason="disarmed")
        if self._state_machine != "FAULT":
            self._state_machine = "DISARMED"
        return {"machine_state": self._state_machine, "armed": False}

    def pop_pending_results(self) -> list[dict[str, Any]]:
        out = list(self._pending_results)
        self._pending_results.clear()
        return out

    def clear_fault(self, *, recover_hardware: bool = True) -> dict[str, Any]:
        if self._active is not None:
            res = self.stop_segment(reason="clear_fault")
            self._pending_results.append(res)
        if recover_hardware and hasattr(self.device, "recover_explicit"):
            self.device.recover_explicit()
        self._fault_reason = None
        self._active = None
        self._state_machine = "DISARMED"
        return {"machine_state": self._state_machine, "fault": None}

    def sample_state(self) -> dict[str, Any]:
        raw = dict(self.device.read_state())
        now_ns = int(self._clock_ns())
        self._sample_id += 1
        self._sample_times[self._sample_id] = now_ns
        if len(self._sample_times) > 256:
            oldest = self._sample_id - 256
            self._sample_times.pop(oldest, None)
        raw["sample_id"] = self._sample_id
        raw["t_nuc_ns"] = now_ns
        raw["machine_state"] = self._state_machine
        raw["fault"] = self._fault_reason
        self._last_state = raw
        return raw

    def _effective_deadman_ms(self, cfg: ActiveControllerConfig | None = None) -> float:
        base = float(self._limits["safety"].get("deadman_ms", 200.0))
        if cfg is not None and cfg.mode == "custom":
            rate = max(5.0, float(cfg.rate_hz or 30.0))
            return max(base, 2.5 * 1000.0 / rate)
        return base

    def _check_sample_fresh(self, sample_id: int | None, now_ns: int) -> None:
        if sample_id is None:
            return
        ts = self._sample_times.get(int(sample_id))
        if ts is None:
            raise EngineError(f"stale or unknown sample_id {sample_id}")
        age_ms = (now_ns - ts) / 1e6
        base_age_ms = float(self._limits["safety"].get("max_sample_age_ms", 250.0))
        active_cfg = self._active.config_snapshot if self._active is not None else None
        max_age_ms = max(base_age_ms, 1.5 * self._effective_deadman_ms(active_cfg)) if (active_cfg and active_cfg.mode == "custom") else base_age_ms
        if age_ms > max_age_ms:
            raise EngineError(f"sample_id {sample_id} age {age_ms:.1f} ms exceeds {max_age_ms:.1f} ms")

    def _clamp_vec_bounds(
        self,
        val: np.ndarray,
        bounds: dict[str, Any],
        field_name: str,
        clamped_out: list[str],
        *,
        prev: np.ndarray | None = None,
        dt_s: float | None = None,
    ) -> np.ndarray:
        lo = np.asarray(bounds["min"], dtype=np.float64)
        hi = np.asarray(bounds["max"], dtype=np.float64)
        clipped = np.clip(val, lo, hi)
        if field_name not in clamped_out and not np.allclose(clipped, val, atol=1e-12):
            clamped_out.append(field_name)
        rate = bounds.get("rate_per_s")
        if prev is not None and dt_s is not None and rate is not None and dt_s > 0.0:
            # Slew-limit upward stiffening only so contact-triggered softening drops stiffness immediately!
            max_step = float(rate) * float(dt_s)
            slewed = np.minimum(clipped, prev + max_step)
            if not np.allclose(slewed, clipped, atol=1e-12):
                if f"{field_name}_slew" not in clamped_out:
                    clamped_out.append(f"{field_name}_slew")
            clipped = slewed
        return clipped

    def _validate_workspace_pos(self, pos: np.ndarray, name: str = "pos") -> None:
        safety = self._limits["safety"]
        w_min = np.asarray(safety["workspace_min_m"], dtype=np.float64)
        w_max = np.asarray(safety["workspace_max_m"], dtype=np.float64)
        if np.any(pos < w_min) or np.any(pos > w_max):
            raise EngineError(
                f"{name}={np.round(pos, 4).tolist()} outside workspace [{w_min.tolist()}, {w_max.tolist()}]"
            )

    def _validate_joint_pos(self, q: np.ndarray, name: str = "q") -> None:
        jlim = np.asarray(self._caps["joint_limits_rad"], dtype=np.float64)
        if np.any(q < jlim[:, 0]) or np.any(q > jlim[:, 1]):
            raise EngineError(f"{name} exceeds joint_limits_rad")

    def _build_validated_config(
        self,
        params: dict[str, Any],
        *,
        base: ActiveControllerConfig | None = None,
        strict_bounds: bool = False,
    ) -> tuple[ActiveControllerConfig, list[str]]:
        mode = str(params.get("mode", base.mode if base is not None else self._config.mode))
        supported = set(self._caps.get("modes", ()))
        if mode not in supported:
            raise EngineError(f"unsupported controller mode {mode!r}; supported={sorted(supported)}")

        # Same mode (and same custom inner_mode) preserves omitted fields; switching mode or inner_mode resets cleanly
        # so high gains from cartesian_impedance (e.g. kp_pos=3000) never leak into osc (max 1500).
        req_inner = str(params["inner_mode"]) if (mode == "custom" and params.get("inner_mode") is not None) else None
        same_inner = (mode != "custom") or (req_inner is None) or (base is not None and base.inner_mode == req_inner)
        cfg = copy.deepcopy(base) if (base is not None and base.mode == mode and same_inner) else ActiveControllerConfig(mode=mode)
        clamped: list[str] = []

        if mode == "custom":
            inner = req_inner or cfg.inner_mode or "cartesian_impedance"
            allowed_inner = set(self._caps.get("custom_inner_modes", ("cartesian_impedance", "osc", "joint_pd")))
            if inner not in allowed_inner or inner == "custom":
                raise EngineError(f"invalid custom inner_mode {inner!r}; allowed={sorted(allowed_inner)}")
            cfg.inner_mode = inner
            if "rate_hz" in params and params["rate_hz"] is not None:
                rate = float(params["rate_hz"])
                if not math.isfinite(rate) or not (5.0 <= rate <= 100.0):
                    raise EngineError(f"custom rate_hz must be in [5, 100], got {rate}")
                cfg.rate_hz = rate
            gain_mode = inner
        else:
            gain_mode = mode

        lim = self._limits.get(gain_mode, {})

        def _apply_vec(key: str, expected_len: int) -> None:
            if key not in params or params[key] is None:
                return
            arr = _is_finite_vec(params[key], expected_len, key)
            if key in lim and isinstance(lim[key], dict) and "min" in lim[key]:
                if strict_bounds:
                    lo = np.asarray(lim[key]["min"], dtype=np.float64)
                    hi = np.asarray(lim[key]["max"], dtype=np.float64)
                    if np.any(arr < lo) or np.any(arr > hi):
                        raise EngineError(f"{key} out of hardware bounds [{lo.tolist()}, {hi.tolist()}]")
                arr = self._clamp_vec_bounds(arr, lim[key], key, clamped)
            setattr(cfg, key, arr.tolist())

        if gain_mode in ("osc", "cartesian_impedance", "hybrid_force"):
            _apply_vec("kp_pos", 3)
            _apply_vec("kp_ori", 3)
            _apply_vec("damping", 6)
            _apply_vec("wrench_ff", 6)
            if "use_local_frame" in params and params["use_local_frame"] is not None:
                cfg.use_local_frame = bool(params["use_local_frame"])
            if "q_null" in params and params["q_null"] is not None:
                qn = _is_finite_vec(params["q_null"], self._dof, "q_null")
                self._validate_joint_pos(qn, "q_null")
                cfg.q_null = qn.tolist()
            if "k_null" in params and params["k_null"] is not None:
                kn = float(params["k_null"])
                if not math.isfinite(kn) or kn < 0.0:
                    raise EngineError("k_null must be finite and >= 0")
                k_max = float(lim.get("k_null", {}).get("max", 60.0))
                if kn > k_max:
                    if strict_bounds:
                        raise EngineError(f"k_null {kn} exceeds max {k_max}")
                    kn = k_max
                    clamped.append("k_null")
                cfg.k_null = kn
            # Default gains when not provided
            if cfg.kp_pos is None:
                cfg.kp_pos = [500.0, 500.0, 500.0] if gain_mode == "osc" else [2200.0, 2200.0, 2200.0]
            if cfg.kp_ori is None:
                cfg.kp_ori = [300.0, 300.0, 300.0] if gain_mode == "osc" else [160.0, 160.0, 80.0]

        if gain_mode in ("joint_pd", "ik_pd"):
            _apply_vec("kp_joint", self._dof)
            _apply_vec("kd_joint", self._dof)
            if gain_mode == "joint_pd":
                _apply_vec("cartesian_stiffness", 6)
                _apply_vec("cartesian_damping", 6)
            if cfg.kp_joint is None:
                base_k = [180.0, 180.0, 160.0, 160.0, 100.0, 80.0, 60.0]
                if self._dof <= len(base_k):
                    cfg.kp_joint = base_k[: self._dof]
                else:
                    cfg.kp_joint = [base_k[i % len(base_k)] for i in range(self._dof)]
            if cfg.kd_joint is None:
                cfg.kd_joint = [round(2.0 * math.sqrt(k), 3) for k in cfg.kp_joint]

        if gain_mode == "hybrid_force":
            if not self._caps.get("has_ft_sensor", False):
                raise EngineError("hybrid_force requires a force/wrench sensor")
            if "force_axis" in params and params["force_axis"] is not None:
                cfg.force_axis = _parse_force_axis(params["force_axis"]).tolist()
            elif cfg.force_axis is None:
                cfg.force_axis = [0.0, 0.0, -1.0]
            if "force_target_n" in params and params["force_target_n"] is not None:
                ft = float(params["force_target_n"])
                flim = lim["force_target_n"]
                if not math.isfinite(ft) or ft < 0.0:
                    raise EngineError("force_target_n must be nonnegative and finite")
                if strict_bounds and (ft < flim["min"] or ft > flim["max"]):
                    raise EngineError(f"force_target_n {ft} outside [{flim['min']}, {flim['max']}]")
                ft_c = float(np.clip(ft, flim["min"], flim["max"]))
                if ft_c != ft:
                    clamped.append("force_target_n")
                cfg.force_target_n = ft_c
            elif cfg.force_target_n is None:
                cfg.force_target_n = 5.0
            for key in ("admittance_damping_ns_m", "admittance_stiffness_n_m"):
                if params.get(key) is not None:
                    value = float(params[key])
                    clipped = float(np.clip(value, lim[key]["min"], lim[key]["max"]))
                    if clipped != value:
                        clamped.append(key)
                    setattr(cfg, key, clipped)

        if gain_mode == "joint_traj" and "relative_dynamics_factor" in params and params["relative_dynamics_factor"] is not None:
            rdf = float(params["relative_dynamics_factor"])
            lo, hi = self._limits["joint_traj"]["relative_dynamics_factor"]
            rdf_c = float(np.clip(rdf, lo, hi))
            if rdf_c != rdf:
                clamped.append("relative_dynamics_factor")
            cfg.relative_dynamics_factor = rdf_c

        return cfg, clamped

    def configure(self, params: dict[str, Any]) -> dict[str, Any]:
        if self._state_machine == "RUNNING":
            raise EngineError("cannot call configure while a segment is running")
        cfg, clamped = self._build_validated_config(params, base=self._config, strict_bounds=False)
        self._config = cfg
        self._config_rev += 1
        return {
            "installed": True,
            "active_controller": self._config.to_dict(),
            "clamped_fields": clamped,
            "config_rev": self._config_rev,
        }

    def start_segment(self, segment_id: int, body: dict[str, Any]) -> dict[str, Any]:
        if self._state_machine != "IDLE":
            raise EngineError(f"cannot start segment in state {self._state_machine} (fault={self._fault_reason})")
        if not self._grip_idle_evt.is_set() and not self._quiesce_streaming_gripper(timeout_s=1.0):
            raise EngineError("previous streaming gripper command is still in flight; retry once gripper settles")
        now_ns = int(self._clock_ns())
        self._check_sample_fresh(body.get("sample_id"), now_ns)

        # Optional per-call override (auto-rolled back on segment exit because self._config is untouched).
        overrides = dict(body.get("overrides") or {})
        goal = dict(body.get("goal") or {})
        dual_goal_peek = goal.get("dual_arm") if isinstance(goal.get("dual_arm"), dict) else None
        has_q_goal = any(goal.get(k) is not None for k in ("q_target", "q_waypoints")) or (
            dual_goal_peek is not None
            and any(dual_goal_peek.get(k) is not None for k in ("left_q_target", "right_q_target", "left_q_waypoints", "right_q_waypoints"))
        )
        has_ee_goal = goal.get("ee_poses") is not None
        has_custom_goal = goal.get("custom_goal") is not None
        cart_ov_keys = ("kp_pos", "kp_ori", "damping", "wrench_ff", "use_local_frame")
        joint_ov_keys = ("kp_joint", "kd_joint")
        has_cart_ov = any(overrides.get(k) is not None for k in cart_ov_keys)
        has_joint_ov = any(overrides.get(k) is not None for k in joint_ov_keys)
        if has_cart_ov and has_joint_ov:
            raise EngineError("cannot combine Cartesian overrides (kp_pos/kp_ori/damping/wrench_ff) with joint overrides (kp_joint/kd_joint)")
        supported_modes = set(self._caps.get("modes", ()))
        promoted_mode: str | None = None
        if self._config.mode == "custom" and (has_ee_goal or has_q_goal) and not has_custom_goal:
            # Allow interleaving built-in moves while keeping persistent custom policy alive!
            if has_cart_ov:
                if has_q_goal and not has_ee_goal:
                    raise EngineError("Cartesian per-call overrides cannot be used with joint targets q_target/q_waypoints")
                promoted_mode = "cartesian_impedance" if "cartesian_impedance" in supported_modes else (self._config.inner_mode or "osc")
            elif has_joint_ov:
                promoted_mode = "ik_pd" if (has_ee_goal and not has_q_goal) else "joint_pd"
            elif has_q_goal:
                promoted_mode = "joint_traj" if "joint_traj" in supported_modes else "joint_pd"
            else:
                inner = self._config.inner_mode or "cartesian_impedance"
                promoted_mode = inner if inner in ("osc", "cartesian_impedance", "ik_pd", "joint_pd") else "joint_traj"
            if promoted_mode not in supported_modes:
                raise EngineError(f"{promoted_mode} not supported for built-in segment")
        elif self._config.mode != "custom":
            if has_cart_ov:
                if has_q_goal and not has_ee_goal:
                    raise EngineError("Cartesian per-call overrides cannot be used with joint targets q_target/q_waypoints")
                if self._config.mode in ("joint_traj", "joint_pd", "ik_pd"):
                    if not has_ee_goal:
                        raise EngineError("Cartesian per-call overrides require ee_poses")
                    if "cartesian_impedance" not in supported_modes:
                        raise EngineError("cartesian_impedance not supported for per-call Cartesian overrides")
                    promoted_mode = "cartesian_impedance"
            elif has_joint_ov:
                desired_jmode = "ik_pd" if (has_ee_goal and not has_q_goal) else "joint_pd"
                if self._config.mode != desired_jmode:
                    if desired_jmode not in supported_modes:
                        raise EngineError(f"{desired_jmode} not supported for per-call joint overrides")
                    promoted_mode = desired_jmode
            elif has_q_goal and self._config.mode in ("osc", "cartesian_impedance", "hybrid_force"):
                promoted_mode = "joint_traj"
        if promoted_mode is not None:
            seg_cfg, clamped = self._build_validated_config(
                {"mode": promoted_mode, **overrides},
                base=None,
                strict_bounds=False,
            )
        elif overrides:
            seg_cfg, clamped = self._build_validated_config(
                {"mode": self._config.mode, **overrides},
                base=self._config,
                strict_bounds=False,
            )
        else:
            seg_cfg, clamped = copy.deepcopy(self._config), []

        self._pop_grip_error()
        state0 = self.sample_state()
        if state0.get("in_reflex"):
            self._latch_fault("robot_in_reflex_before_start")
            raise EngineError("robot is in reflex state; explicit clear_fault required")

        # Pure gripper-only action (zero arm motion)
        dual_goal = goal.get("dual_arm") if isinstance(goal.get("dual_arm"), dict) else None
        if dual_goal is not None:
            # Normalize dual_arm q targets into full joint vector (preserving current q on omitted arm)
            side_dof = self._dof // 2
            cur_q_full = np.asarray(state0["q"], dtype=np.float64).reshape(self._dof)
            if dual_goal.get("left_q_target") is not None or dual_goal.get("right_q_target") is not None:
                ql = _is_finite_vec(dual_goal["left_q_target"], side_dof, "left_q_target") if dual_goal.get("left_q_target") is not None else cur_q_full[:side_dof]
                qr = _is_finite_vec(dual_goal["right_q_target"], side_dof, "right_q_target") if dual_goal.get("right_q_target") is not None else cur_q_full[side_dof:]
                goal["q_target"] = np.concatenate([ql, qr]).tolist()
            elif dual_goal.get("left_q_waypoints") is not None or dual_goal.get("right_q_waypoints") is not None:
                lw = [np.asarray(v, dtype=np.float64) for v in (dual_goal.get("left_q_waypoints") or [])]
                rw = [np.asarray(v, dtype=np.float64) for v in (dual_goal.get("right_q_waypoints") or [])]
                n_w = max(len(lw), len(rw))
                q_comb = []
                for idx in range(n_w):
                    ql = lw[min(idx, len(lw) - 1)] if lw else cur_q_full[:side_dof]
                    qr = rw[min(idx, len(rw) - 1)] if rw else cur_q_full[side_dof:]
                    q_comb.append(np.concatenate([ql, qr]).tolist())
                goal["q_waypoints"] = q_comb

        has_arm_goal = any(
            goal.get(k) is not None for k in ("ee_poses", "q_target", "q_waypoints", "custom_goal")
        )
        if not has_arm_goal and (goal.get("gripper") is not None or (dual_goal is not None and (dual_goal.get("gripper_left") is not None or dual_goal.get("gripper_right") is not None))):
            if not self._quiesce_streaming_gripper():
                raise EngineError("previous streaming gripper command is still in flight; retry once gripper settles")
            g_res: Any = None
            if goal.get("gripper") is not None:
                g_res = self.device.set_gripper(float(goal["gripper"]))
            elif dual_goal is not None:
                g_res = {}
                for side in ("left", "right"):
                    if dual_goal.get(f"gripper_{side}") is not None:
                        if hasattr(self.device, "set_dual_gripper"):
                            g_res[side] = self.device.set_dual_gripper(side, float(dual_goal[f"gripper_{side}"]))
                        else:
                            g_res[side] = self.device.set_gripper(float(dual_goal[f"gripper_{side}"]))
            state1 = self.sample_state()
            return {
                "started": True,
                "immediate_result": {
                    "segment": segment_id,
                    "steps_executed": 1,
                    "stop_trigger": "gripper_completed",
                    "state": state1,
                    "gripper_result": g_res,
                    "force_peak_n": state1.get("force_norm_n") if self._caps.get("has_ft_sensor") else None,
                    "clamped_fields": clamped,
                    "guard_events": [],
                    "samples": [state1],
                },
            }

        eff_mode = seg_cfg.inner_mode if seg_cfg.mode == "custom" else seg_cfg.mode
        assert eff_mode is not None

        lim_mode = self._limits.get(eff_mode, self._limits["joint_traj"])
        seg_max_s = float(lim_mode.get("segment_max_s", 30.0))
        req_dur = body.get("duration_s")
        duration_s = float(req_dur) if req_dur is not None else min(10.0, seg_max_s)
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            raise EngineError(f"duration_s must be positive finite, got {duration_s}")
        if duration_s > seg_max_s:
            duration_s = seg_max_s
            clamped.append("duration_s")

        stop_cond = dict(body.get("stop_conditions") or {})
        hard_force_n = float(self._limits["safety"]["hard_force_abort_n"])
        user_force_n = stop_cond.get("max_force_n")
        if user_force_n is not None:
            user_force_n = float(user_force_n)
            if not math.isfinite(user_force_n) or user_force_n <= 0.0:
                raise EngineError("stop_conditions.max_force_n must be positive finite")
            if user_force_n > hard_force_n:
                user_force_n = hard_force_n
                clamped.append("max_force_n")

        # Validate goals BEFORE calling device.start_* (zero partial moves on bad input!).
        pose_wps: list[tuple[np.ndarray, np.ndarray, float]] = []
        q_wps: list[np.ndarray] = []
        cur_pos = np.asarray(state0["ee_pos_m"], dtype=np.float64) if state0.get("ee_pos_m") is not None else np.zeros(3, dtype=np.float64)
        cur_quat = _normalize_quat_wxyz(state0["ee_quat_wxyz"]) if state0.get("ee_quat_wxyz") is not None else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cur_q = np.asarray(state0["q"], dtype=np.float64)

        if goal.get("ee_poses") is not None:
            raw_poses = goal["ee_poses"]
            if not isinstance(raw_poses, list) or not (1 <= len(raw_poses) <= 256):
                raise EngineError("ee_poses must be a list of 1..256 pose targets")
            safety_lim = self._limits.get("safety", {})
            v_lim = float(safety_lim.get("max_linear_vel_mps", lim_mode.get("max_vel_mps", 1.20)))
            w_lim = float(safety_lim.get("max_angular_vel_rad_s", lim_mode.get("max_ori_vel_rps", 2.50)))
            prev_p, prev_q = cur_pos, cur_quat
            for idx, item in enumerate(raw_poses):
                p = _is_finite_vec(item["pos"], 3, f"ee_poses[{idx}].pos")
                self._validate_workspace_pos(p, f"ee_poses[{idx}].pos")
                q_wxyz = _normalize_quat_wxyz(item["quat_wxyz"], f"ee_poses[{idx}].quat_wxyz") if item.get("quat_wxyz") is not None else cur_quat.copy()
                dist_m = float(np.linalg.norm(p - prev_p))
                ang_rad = float(np.linalg.norm(orientation_error_world(quat_wxyz_to_rot(prev_q), quat_wxyz_to_rot(q_wxyz))))
                if item.get("duration_s") is not None:
                    seg_d = float(item["duration_s"])
                elif req_dur is None:
                    # Size default cruise duration from actual displacement so short 1 cm moves don't crawl for 7.5 s!
                    seg_d = min((0.75 * duration_s) / len(raw_poses), max(0.20, dist_m / 0.25, ang_rad / 1.0))
                else:
                    seg_d = max(0.05, (0.75 * duration_s) / len(raw_poses))
                min_d = max(0.05, dist_m / max(v_lim, 1e-3), ang_rad / max(w_lim, 1e-3))
                if eff_mode in ("osc", "cartesian_impedance", "hybrid_force") and seg_d < min_d:
                    seg_d = min_d
                    if "waypoint_vel" not in clamped:
                        clamped.append("waypoint_vel")
                pose_wps.append((p, q_wxyz, max(0.05, seg_d)))
                prev_p, prev_q = p, q_wxyz
            if req_dur is None and pose_wps:
                total_wp_d = sum(d for _, _, d in pose_wps)
                if total_wp_d + 1.5 > duration_s:
                    duration_s = min(seg_max_s, total_wp_d + 1.5)
        if goal.get("q_target") is not None:
            qt = _is_finite_vec(goal["q_target"], self._dof, "q_target")
            self._validate_joint_pos(qt, "q_target")
            q_wps = [qt]
        elif goal.get("q_waypoints") is not None:
            raw_qs = goal["q_waypoints"]
            if not isinstance(raw_qs, list) or not (1 <= len(raw_qs) <= 256):
                raise EngineError("q_waypoints must be a list of 1..256 joint vectors")
            for idx, q_item in enumerate(raw_qs):
                qv = _is_finite_vec(q_item, self._dof, f"q_waypoints[{idx}]")
                self._validate_joint_pos(qv, f"q_waypoints[{idx}]")
                q_wps.append(qv)

        if eff_mode in ("ik_pd", "joint_pd", "joint_traj") and pose_wps and not q_wps:
            q_seed = cur_q.copy()
            for p_t, q_t, _ in pose_wps:
                q_sol = self._solve_ik(p_t, quat_wxyz_to_rot(q_t), q_seed, seg_cfg)
                q_wps.append(q_sol)
                q_seed = q_sol

        # Launch hardware tracker / motion with native 1 kHz reactions attached BEFORE move().
        if eff_mode == "joint_traj":
            if not q_wps:
                raise EngineError("joint_traj requires q_target, q_waypoints, or ee_poses")
            self.device.start_joint_waypoints(
                [q.tolist() for q in q_wps],
                hard_force_limit_n=hard_force_n,
                user_force_limit_n=user_force_n,
                segment_max_s=duration_s,
                relative_dynamics_factor=seg_cfg.relative_dynamics_factor,
            )
        elif eff_mode in ("osc", "cartesian_impedance", "hybrid_force"):
            self.device.start_cartesian_tracker(
                use_operational_space=(eff_mode == "osc"),
                use_local_frame=bool(seg_cfg.use_local_frame),
                kp_pos=seg_cfg.kp_pos,
                kp_ori=seg_cfg.kp_ori,
                damping=seg_cfg.damping,
                q_null=seg_cfg.q_null,
                k_null=seg_cfg.k_null,
                hard_force_limit_n=hard_force_n,
                user_force_limit_n=user_force_n,
                segment_max_s=duration_s,
            )
        elif eff_mode in ("joint_pd", "ik_pd"):
            self.device.start_joint_tracker(
                kp_joint=seg_cfg.kp_joint,
                kd_joint=seg_cfg.kd_joint,
                cartesian_stiffness=seg_cfg.cartesian_stiffness if eff_mode == "joint_pd" else None,
                cartesian_damping=seg_cfg.cartesian_damping if eff_mode == "joint_pd" else None,
                hard_force_limit_n=hard_force_n,
                user_force_limit_n=user_force_n,
                segment_max_s=duration_s,
            )
        else:
            raise EngineError(f"unsupported effective mode {eff_mode!r}")

        start_ns = int(self._clock_ns())
        deadman_ns = int(self._effective_deadman_ms(seg_cfg) * 1e6)
        deadline_ns = start_ns + int(duration_s * 1e9)
        lease_ns = min(deadline_ns, start_ns + deadman_ns)

        last_gains: dict[str, np.ndarray] = {}
        if seg_cfg.kp_pos is not None:
            last_gains["kp_pos"] = np.asarray(seg_cfg.kp_pos, dtype=np.float64)
        if seg_cfg.kp_ori is not None:
            last_gains["kp_ori"] = np.asarray(seg_cfg.kp_ori, dtype=np.float64)
        if seg_cfg.damping is not None:
            last_gains["damping"] = np.asarray(seg_cfg.damping, dtype=np.float64)
        if seg_cfg.kp_joint is not None:
            last_gains["kp_joint"] = np.asarray(seg_cfg.kp_joint, dtype=np.float64)
        if seg_cfg.kd_joint is not None:
            last_gains["kd_joint"] = np.asarray(seg_cfg.kd_joint, dtype=np.float64)

        self._active = SegmentState(
            segment_id=int(segment_id),
            mode=seg_cfg.mode,
            effective_mode=eff_mode,
            config_snapshot=seg_cfg,
            clamped_fields=list(clamped),
            start_ns=start_ns,
            deadline_ns=deadline_ns,
            lease_deadline_ns=lease_ns,
            stop_conditions=stop_cond,
            goal=goal,
            pose_waypoints=pose_wps,
            q_waypoints=q_wps,
            last_gains=last_gains,
            last_step_ns=start_ns,
            probe_anchor_pos=cur_pos.copy(),
            current_pos_target=cur_pos.copy() if eff_mode == "hybrid_force" else (pose_wps[0][0].copy() if pose_wps else cur_pos.copy()),
            current_quat_target=pose_wps[0][1].copy() if pose_wps else cur_quat.copy(),
            current_q_target=q_wps[0].copy() if q_wps else cur_q.copy(),
            current_wrench_ff=np.asarray(seg_cfg.wrench_ff, dtype=np.float64) if seg_cfg.wrench_ff is not None else None,
        )
        self._state_machine = "RUNNING"
        return {
            "started": True,
            "segment": segment_id,
            "effective_mode": eff_mode,
            "duration_s": duration_s,
            "clamped_fields": clamped,
        }

    def _solve_ik(
        self,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        q_init: np.ndarray,
        cfg: ActiveControllerConfig,
        *,
        allow_best_effort: bool = False,
    ) -> np.ndarray:
        if not hasattr(self.device, "solve_fk_and_jacobian"):
            raise EngineError("device does not expose solve_fk_and_jacobian for IK")
        jlim = np.asarray(self._caps["joint_limits_rad"], dtype=np.float64)
        j_lo, j_hi = jlim[:, 0] + 0.02, jlim[:, 1] - 0.02
        q_null = np.asarray(cfg.q_null, dtype=np.float64) if cfg.q_null is not None else None
        seeds = [np.clip(q_init.copy(), j_lo, j_hi)]
        q_home = self._caps.get("q_home_rad")
        if q_home is not None and len(q_home) == self._dof:
            seeds.append(np.clip(np.asarray(q_home, dtype=np.float64), j_lo, j_hi))
        best_q = seeds[0]
        best_err = (1e9, 1e9)
        for seed in seeds:
            q = seed.copy()
            for _ in range(120):
                p, R, J = self.device.solve_fk_and_jacobian(q)
                ep = target_pos - p
                er = orientation_error_world(R, target_R)
                pe = float(np.linalg.norm(ep))
                oe = float(np.linalg.norm(er))
                if pe < 5e-4 and oe < 3e-3:
                    return q
                q = nullspace_ik_step(
                    q, p, R, target_pos, target_R, J,
                    q_null=q_null,
                    k_null=float(cfg.k_null) if q_null is not None else 0.0,
                    j_low=j_lo,
                    j_high=j_hi,
                    orientation_error=er,
                )
            p, R, _ = self.device.solve_fk_and_jacobian(q)
            pe = float(np.linalg.norm(target_pos - p))
            oe = float(np.linalg.norm(orientation_error_world(R, target_R)))
            if (pe, oe) < best_err:
                best_err = (pe, oe)
                best_q = q
            if pe <= 5e-3 and oe <= 2e-2:
                return q
        pos_err, ori_err = best_err
        if allow_best_effort and pos_err <= 0.03 and ori_err <= 0.15:
            return best_q
        raise EngineError(f"IK did not converge (pos_err={pos_err:.4f}m, ori_err={ori_err:.4f}rad)")

    def renew_lease(self, segment_id: int, *, sample_id: int | None = None) -> dict[str, Any]:
        seg = self._active
        if seg is None or seg.segment_id != int(segment_id) or seg.done:
            raise EngineError(f"no active segment {segment_id} to renew")
        if seg.mode == "custom":
            raise EngineError("custom segments require live streaming policy updates, not plain renew")
        now_ns = int(self._clock_ns())
        exp_reason = seg.expiry_reason(now_ns)
        if exp_reason is not None:
            res = self.stop_segment(reason=exp_reason)
            self._pending_results.append(res)
            raise EngineError(f"{exp_reason} expired before renew")
        self._check_sample_fresh(sample_id, now_ns)
        anchor_ns = self._sample_times[int(sample_id)] if sample_id is not None else now_ns
        deadman_ns = int(float(self._limits["safety"].get("deadman_ms", 200.0)) * 1e6)
        seg.lease_deadline_ns = max(seg.lease_deadline_ns, min(seg.deadline_ns, anchor_ns + deadman_ns))
        return {"renewed": True, "segment": segment_id, "lease_remaining_ms": max(0.0, (seg.lease_deadline_ns - now_ns) / 1e6)}

    def update_streaming(self, segment_id: int, body: dict[str, Any]) -> dict[str, Any]:
        """Accept a live 20–50 Hz custom policy action (target + optional gains + wrench_ff + stop)."""
        seg = self._active
        if seg is None or seg.segment_id != int(segment_id) or seg.done:
            raise EngineError(f"no active segment {segment_id}")
        now_ns = int(self._clock_ns())
        exp_reason = seg.expiry_reason(now_ns)
        if exp_reason is not None:
            res = self.stop_segment(reason=exp_reason)
            self._pending_results.append(res)
            raise EngineError(f"{exp_reason} expired before update")
        self._check_sample_fresh(body.get("sample_id"), now_ns)

        action = dict(body.get("action") or {})
        if action.get("stop"):
            stop_g = {
                k: float(action[k])
                for k in ("gripper", "gripper_left", "gripper_right")
                if action.get(k) is not None
            }
            res = self.stop_segment(
                reason=str(action.get("reason") or "custom_stop"),
                clean_custom_stop=True,
                stop_action_gripper=stop_g or None,
            )
            return {"stopped": True, "result": res}

        prev_stream_ns = seg.last_stream_ns if seg.last_stream_ns is not None else seg.start_ns
        dt_s = max(1e-3, min(0.25, (now_ns - prev_stream_ns) / 1e9))
        eff = seg.effective_mode
        lim = self._limits.get(eff, {})
        gains_in = action.get("gains") if isinstance(action.get("gains"), dict) else {}

        # Merge & slew-limit gains
        kp_pos = kp_ori = damping = kp_joint = kd_joint = None
        if eff in ("osc", "cartesian_impedance", "hybrid_force"):
            bad_joint = [k for k in ("q_target", "q_left", "q_right") if action.get(k) is not None]
            if bad_joint:
                raise EngineError(f"custom action keys {bad_joint} are invalid for Cartesian inner_mode={eff!r}; return pos/quat_wxyz")
            if gains_in.get("kp_pos") is not None:
                v = _is_finite_vec(gains_in["kp_pos"], 3, "gains.kp_pos")
                kp_pos = self._clamp_vec_bounds(v, lim["kp_pos"], "kp_pos", seg.clamped_fields, prev=seg.last_gains.get("kp_pos"), dt_s=dt_s)
                seg.last_gains["kp_pos"] = kp_pos
            if gains_in.get("kp_ori") is not None:
                v = _is_finite_vec(gains_in["kp_ori"], 3, "gains.kp_ori")
                kp_ori = self._clamp_vec_bounds(v, lim["kp_ori"], "kp_ori", seg.clamped_fields, prev=seg.last_gains.get("kp_ori"), dt_s=dt_s)
                seg.last_gains["kp_ori"] = kp_ori
            if gains_in.get("damping") is not None:
                v = _is_finite_vec(gains_in["damping"], 6, "gains.damping")
                damping = self._clamp_vec_bounds(v, lim["damping"], "damping", seg.clamped_fields, prev=seg.last_gains.get("damping"), dt_s=dt_s)
                seg.last_gains["damping"] = damping
            if action.get("wrench_ff") is not None:
                w = _is_finite_vec(action["wrench_ff"], 6, "wrench_ff")
                seg.current_wrench_ff = self._clamp_vec_bounds(w, lim["wrench_ff"], "wrench_ff", seg.clamped_fields)
            if action.get("force_target_n") is not None and eff == "hybrid_force":
                ft = float(action["force_target_n"])
                flim = lim["force_target_n"]
                seg.config_snapshot.force_target_n = float(np.clip(ft, flim["min"], flim["max"]))
                if ft != seg.config_snapshot.force_target_n and "force_target_n" not in seg.clamped_fields:
                    seg.clamped_fields.append("force_target_n")
            safety_lim = self._limits.get("safety", {})
            if action.get("pos") is not None:
                pos = _is_finite_vec(action["pos"], 3, "pos")
                self._validate_workspace_pos(pos, "custom.pos")
                v_lim = float(safety_lim.get("max_linear_vel_mps", lim.get("max_vel_mps", 1.20)))
                jump_pos = float(safety_lim.get("max_streaming_pos_jump_m", 0.15))
                if seg.current_pos_target is not None:
                    delta = pos - seg.current_pos_target
                    dist = float(np.linalg.norm(delta))
                    max_step = max(jump_pos, v_lim * dt_s)
                    if dist > max_step and dist > 1e-9:
                        pos = seg.current_pos_target + delta * (max_step / dist)
                        if "pos_vel" not in seg.clamped_fields:
                            seg.clamped_fields.append("pos_vel")
                seg.current_pos_target = pos
            if action.get("quat_wxyz") is not None:
                q_des = _normalize_quat_wxyz(action["quat_wxyz"], "custom.quat_wxyz")
                w_lim = float(safety_lim.get("max_angular_vel_rad_s", lim.get("max_ori_vel_rps", 2.50)))
                jump_ori = float(safety_lim.get("max_streaming_ori_jump_rad", 0.60))
                if seg.current_quat_target is not None:
                    ang = float(np.linalg.norm(orientation_error_world(quat_wxyz_to_rot(seg.current_quat_target), quat_wxyz_to_rot(q_des))))
                    max_ang = max(jump_ori, w_lim * dt_s)
                    if ang > max_ang and ang > 1e-9:
                        q_des = _slerp_quat_wxyz(seg.current_quat_target, q_des, max_ang / ang)
                        if "ori_vel" not in seg.clamped_fields:
                            seg.clamped_fields.append("ori_vel")
                seg.current_quat_target = q_des
            if eff == "hybrid_force":
                # Route all custom hybrid_force references exclusively through _step_hybrid_force()
                # so the probe anchor, normal admittance, and force feedforward are never bypassed!
                if kp_pos is not None:
                    seg.pending_hybrid_gains["kp_pos"] = kp_pos
                if kp_ori is not None:
                    seg.pending_hybrid_gains["kp_ori"] = kp_ori
                if damping is not None:
                    seg.pending_hybrid_gains["damping"] = damping
            else:
                self.device.update_cartesian_target(
                    seg.current_pos_target,
                    seg.current_quat_target,
                    wrench_world_ff=seg.current_wrench_ff,
                    kp_pos=kp_pos,
                    kp_ori=kp_ori,
                    damping=damping,
                )
        elif eff in ("joint_pd", "ik_pd"):
            if eff == "joint_pd" and (action.get("pos") is not None or action.get("quat_wxyz") is not None):
                raise EngineError("custom action keys pos/quat_wxyz are invalid for inner_mode='joint_pd'; return q_target or q_left/q_right")
            if gains_in.get("kp_joint") is not None:
                v = _is_finite_vec(gains_in["kp_joint"], self._dof, "gains.kp_joint")
                kp_joint = self._clamp_vec_bounds(v, lim["kp_joint"], "kp_joint", seg.clamped_fields, prev=seg.last_gains.get("kp_joint"), dt_s=dt_s)
                seg.last_gains["kp_joint"] = kp_joint
            if gains_in.get("kd_joint") is not None:
                v = _is_finite_vec(gains_in["kd_joint"], self._dof, "gains.kd_joint")
                kd_joint = self._clamp_vec_bounds(v, lim["kd_joint"], "kd_joint", seg.clamped_fields, prev=seg.last_gains.get("kd_joint"), dt_s=dt_s)
                seg.last_gains["kd_joint"] = kd_joint
            if action.get("q_target") is not None:
                qt = _is_finite_vec(action["q_target"], self._dof, "q_target")
                self._validate_joint_pos(qt, "custom.q_target")
                seg.current_q_target = qt
            elif action.get("q_left") is not None or action.get("q_right") is not None:
                side_dof = self._dof // 2
                cur_q = np.asarray(self._last_state["q"], dtype=np.float64) if self._last_state else seg.current_q_target
                ql = _is_finite_vec(action["q_left"], side_dof, "q_left") if action.get("q_left") is not None else cur_q[:side_dof]
                qr = _is_finite_vec(action["q_right"], side_dof, "q_right") if action.get("q_right") is not None else cur_q[side_dof:]
                qt = np.concatenate([ql, qr])
                self._validate_joint_pos(qt, "custom.q_dual")
                seg.current_q_target = qt
            elif action.get("pos") is not None and eff == "ik_pd":
                pos = _is_finite_vec(action["pos"], 3, "pos")
                self._validate_workspace_pos(pos, "custom.pos")
                quat = _normalize_quat_wxyz(action["quat_wxyz"]) if action.get("quat_wxyz") is not None else seg.current_quat_target
                q_seed = np.asarray(self._last_state["q"], dtype=np.float64) if self._last_state else seg.current_q_target
                seg.current_q_target = self._solve_ik(pos, quat_wxyz_to_rot(quat), q_seed, seg.config_snapshot, allow_best_effort=True)
            self.device.update_joint_target(
                seg.current_q_target,
                kp_joint=kp_joint,
                kd_joint=kd_joint,
            )
        else:
            raise EngineError(f"streaming update unsupported for effective mode {eff!r}")

        if self._caps.get("has_gripper", False):
            if action.get("gripper") is not None:
                self._dispatch_streaming_gripper("single", float(action["gripper"]))
            if action.get("gripper_left") is not None:
                self._dispatch_streaming_gripper("left", float(action["gripper_left"]))
            if action.get("gripper_right") is not None:
                self._dispatch_streaming_gripper("right", float(action["gripper_right"]))

        # Renew lease anchored at sample timestamp
        anchor_ns = self._sample_times[int(body["sample_id"])] if body.get("sample_id") is not None else now_ns
        deadman_ns = int(self._effective_deadman_ms(seg.config_snapshot) * 1e6)
        seg.lease_deadline_ns = max(seg.lease_deadline_ns, min(seg.deadline_ns, anchor_ns + deadman_ns))
        seg.last_stream_ns = now_ns
        return {"accepted": True, "clamped_fields": list(seg.clamped_fields)}

    def step_supervision(self) -> dict[str, Any] | None:
        """Advance one NUC supervision tick (called at ~100–200 Hz). Returns final result when segment finishes."""
        seg = self._active
        if seg is None or seg.done:
            return None
        now_ns = int(self._clock_ns())
        dt_s = max(1e-4, min(0.05, (now_ns - seg.last_step_ns) / 1e9))
        seg.last_step_ns = now_ns

        # 1. Deadman & segment deadline FIRST (never allow stale lease to issue new targets)
        exp_reason = seg.expiry_reason(now_ns)
        if exp_reason is not None:
            return self.stop_segment(reason=exp_reason)

        # 2. Sample real hardware state & record force accounting BEFORE guard early returns
        st = self.sample_state()
        seg.steps_executed += 1
        seg.samples.append(st)

        g_err = self._pop_grip_error()
        if g_err is not None:
            seg.guard_events.append(f"gripper_error:{g_err}")
            seg.error = g_err
            return self.stop_segment(reason="gripper_error")

        f_norm = st.get("force_norm_n")
        force_valid = bool(st.get("wrench_valid") and f_norm is not None and math.isfinite(float(f_norm)))
        fv: float | None = None
        if force_valid:
            fv = float(f_norm)
            seg.force_valid_samples += 1
            seg.force_peak_n = fv if seg.force_peak_n is None else max(seg.force_peak_n, fv)
        else:
            seg.force_invalid_samples += 1

        # 3. Hardware reflex / collision guard (NO auto-replay!)
        if st.get("in_reflex"):
            seg.guard_events.append("hardware_reflex")
            self._latch_fault("hardware_reflex")
            return self.stop_segment(reason="hardware_reflex")
        cflags = st.get("contact_flags") or {}
        if any(cflags.get("joint_collision") or ()) or any(cflags.get("cartesian_collision") or ()):
            seg.guard_events.append("hardware_collision")
            self._latch_fault("hardware_collision")
            return self.stop_segment(reason="hardware_collision")

        # 3b. Soft joint-limit guard (graceful stop 2.6 deg before mechanical stop; avoids red-light reflex!)
        jlim = self._caps.get("joint_limits_rad")
        q_cur_g = st.get("q")
        dq_cur_g = st.get("dq")
        if jlim is not None and q_cur_g is not None and dq_cur_g is not None:
            margin_rad = 0.045  # ~2.6 deg
            for j_idx in range(min(len(jlim), len(q_cur_g), len(dq_cur_g))):
                lo_j, hi_j = float(jlim[j_idx][0]), float(jlim[j_idx][1])
                qj, dqj = float(q_cur_g[j_idx]), float(dq_cur_g[j_idx])
                if (qj >= hi_j - margin_rad and dqj > 0.02) or (qj <= lo_j + margin_rad and dqj < -0.02):
                    seg.guard_events.append(f"joint_limit_guard:j{j_idx + 1}:{qj:.3f}rad")
                    return self.stop_segment(reason="joint_limit_guard")

        # 4. Force guards (honest null when invalid or unavailable)
        if fv is not None:
            hard_lim = float(self._limits["safety"]["hard_force_abort_n"])
            if fv >= hard_lim:
                seg.guard_events.append(f"hard_force_guard:{fv:.2f}N")
                self._latch_fault(f"hard_force_guard:{fv:.2f}N")
                return self.stop_segment(reason="hard_force_guard")
            user_lim = seg.stop_conditions.get("max_force_n")
            if user_lim is not None and fv >= float(user_lim):
                seg.guard_events.append(f"user_force_guard:{fv:.2f}N")
                return self.stop_segment(reason="user_force_guard")
        else:
            if seg.effective_mode == "hybrid_force" or seg.stop_conditions.get("max_force_n") is not None:
                seg.guard_events.append("wrench_invalid")
                return self.stop_segment(reason="wrench_invalid")

        # 5. Built-in trajectory & NUC-local hybrid_force advancement
        if seg.effective_mode == "joint_traj":
            if not st.get("is_in_control", True):
                q_cur = np.asarray(st.get("q") or (), dtype=np.float64)
                dq_cur = np.asarray(st.get("dq") or (), dtype=np.float64)
                q_tol = float(seg.stop_conditions.get("q_tol_rad", 0.15))
                q_ok = (not seg.q_waypoints) or (q_cur.size == seg.q_waypoints[-1].size and float(np.max(np.abs(seg.q_waypoints[-1] - q_cur))) <= q_tol)
                dq_ok = dq_cur.size == 0 or float(np.max(np.abs(dq_cur))) <= 0.80
                if q_ok and dq_ok:
                    return self.stop_segment(reason="target_reached")
                q_err = float(np.max(np.abs(seg.q_waypoints[-1] - q_cur))) if (seg.q_waypoints and q_cur.size == seg.q_waypoints[-1].size) else -1.0
                dq_max = float(np.max(np.abs(dq_cur))) if dq_cur.size > 0 else 0.0
                seg.guard_events.append(f"motion_aborted:q_err={q_err:.3f},dq={dq_max:.3f}")
                return self.stop_segment(reason="motion_aborted")
            return None

        if seg.effective_mode == "hybrid_force":
            # Runs both for built-in hybrid_force and custom(inner_mode="hybrid_force")
            hf_res = self._step_hybrid_force(seg, st, dt_s, now_ns)
            if hf_res is not None:
                return hf_res
        elif seg.mode != "custom":
            if seg.effective_mode in ("osc", "cartesian_impedance") and seg.pose_waypoints:
                target_p, target_q, reached = self._interpolate_pose_waypoints(seg, now_ns)
                cmd_p, cmd_q = self._apply_outer_integral_trim(seg, st, target_p, target_q, reached, dt_s)
                self.device.update_cartesian_target(cmd_p, cmd_q, wrench_world_ff=seg.current_wrench_ff)
                final_p, final_q, _ = seg.pose_waypoints[-1]
                pos_tol = float(seg.stop_conditions.get("pos_tol_m", 0.0015))
                ori_tol = float(seg.stop_conditions.get("ori_tol_rad", 0.015))
                cur_pos = np.asarray(st["ee_pos_m"], dtype=np.float64)
                cur_rot = quat_wxyz_to_rot(st["ee_quat_wxyz"])
                pos_err = float(np.linalg.norm(final_p - cur_pos))
                ori_err = float(np.linalg.norm(orientation_error_world(cur_rot, quat_wxyz_to_rot(final_q))))
                dq_norm = float(np.linalg.norm(np.asarray(st.get("dq") or [0.0], dtype=np.float64)))
                if (reached or len(seg.pose_waypoints) == 1) and pos_err <= pos_tol and ori_err <= ori_tol and dq_norm <= 0.10:
                    return self.stop_segment(reason="target_reached")
                # Avoid idle waiting until segment_timeout when stiction/contact stalls the arm
                # after the final waypoint outside pos_tol/ori_tol (opt-out via stop_on_settle=False or wrench_ff).
                has_ff = seg.current_wrench_ff is not None and float(np.linalg.norm(seg.current_wrench_ff)) > 1e-3
                stop_on_settle = bool(seg.stop_conditions.get("stop_on_settle", True))
                if reached and stop_on_settle and not has_ff:
                    dq_arr = np.asarray(st.get("dq") or (), dtype=np.float64)
                    vel_still = dq_arr.size == 0 or float(np.max(np.abs(dq_arr))) < 0.01
                    if not vel_still or seg.settled_since_ns is None or seg.settled_anchor_pos is None or seg.settled_anchor_rot is None:
                        seg.settled_since_ns = now_ns if vel_still else None
                        seg.settled_anchor_pos = cur_pos.copy() if vel_still else None
                        seg.settled_anchor_rot = cur_rot.copy() if vel_still else None
                    else:
                        moved_pos = float(np.linalg.norm(cur_pos - seg.settled_anchor_pos))
                        moved_ori = float(np.linalg.norm(orientation_error_world(cur_rot, seg.settled_anchor_rot)))
                        if moved_pos >= 0.00025 or moved_ori >= 0.003:
                            seg.settled_since_ns = now_ns
                            seg.settled_anchor_pos = cur_pos.copy()
                            seg.settled_anchor_rot = cur_rot.copy()
                        elif (now_ns - seg.settled_since_ns) >= 800_000_000:
                            return self.stop_segment(reason="settled")
            elif seg.effective_mode in ("joint_pd", "ik_pd") and seg.q_waypoints:
                # Advance through EVERY intermediate waypoint sequentially (never skip obstacle waypoints!)
                wp_idx = min(seg.q_wp_index, len(seg.q_waypoints) - 1)
                q_t = seg.q_waypoints[wp_idx]
                q_tol = float(seg.stop_conditions.get("q_tol_rad", 0.02))
                q_err = float(np.max(np.abs(q_t - np.asarray(st["q"], dtype=np.float64))))
                if q_err <= q_tol:
                    if wp_idx + 1 < len(seg.q_waypoints):
                        seg.q_wp_index = wp_idx + 1
                        q_t = seg.q_waypoints[seg.q_wp_index]
                    else:
                        self.device.update_joint_target(q_t)
                        return self.stop_segment(reason="target_reached")
                self.device.update_joint_target(q_t)

        if not st.get("is_in_control", True):
            return self.stop_segment(reason="motion_ended")
        return None

    def _interpolate_pose_waypoints(
        self, seg: SegmentState, now_ns: int
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        elapsed_s = max(0.0, (now_ns - seg.start_ns) / 1e9)
        cum = 0.0
        prev_p = np.asarray(seg.samples[0]["ee_pos_m"], dtype=np.float64)
        prev_q = _normalize_quat_wxyz(seg.samples[0]["ee_quat_wxyz"])
        for p, q, dur in seg.pose_waypoints:
            if elapsed_s <= cum + dur:
                alpha = max(0.0, min(1.0, (elapsed_s - cum) / max(dur, 1e-6)))
                return (1.0 - alpha) * prev_p + alpha * p, _slerp_quat_wxyz(prev_q, q, alpha), False
            cum += dur
            prev_p, prev_q = p, q
        return seg.pose_waypoints[-1][0], seg.pose_waypoints[-1][1], True

    def _apply_outer_integral_trim(
        self,
        seg: SegmentState,
        st: dict[str, Any],
        target_p: np.ndarray,
        target_q: np.ndarray,
        reached: bool,
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Contact-interlocked, force/torque-bounded outer-loop XYZ + RPY integral trim for free-air friction."""
        cfg = seg.config_snapshot
        kp_pos = cfg.kp_pos if cfg.kp_pos is not None else [450.0, 450.0, 450.0]
        kp_ori = cfg.kp_ori if cfg.kp_ori is not None else [300.0, 300.0, 300.0]
        pos_local_soft = bool(cfg.use_local_frame and min(float(k) for k in kp_pos) < 150.0)
        ori_local_soft = bool(cfg.use_local_frame and min(float(k) for k in kp_ori) < 50.0)

        f_norm = st.get("force_norm_n")
        wrench_ok = bool(st.get("wrench_valid")) and f_norm is not None and math.isfinite(float(f_norm))
        cflags = st.get("contact_flags") or {}
        hw_contact = any(cflags.get("joint_contact") or ()) or any(cflags.get("cartesian_contact") or ())

        cur_pos = np.asarray(st["ee_pos_m"], dtype=np.float64)
        dq_norm = float(np.linalg.norm(np.asarray(st.get("dq") or [0.0], dtype=np.float64)))
        settled = bool(reached and dq_norm <= 0.15)
        at_rest = bool(reached and dq_norm <= 0.04)

        user_lim = seg.stop_conditions.get("max_force_n")
        contact_abs_n = 7.5 if user_lim is None else min(7.5, 0.75 * float(user_lim))

        if wrench_ok:
            fv = float(f_norm)
            # Only anchor free-air force baseline once the arm is actually at rest (dq <= 0.04)
            # so deceleration friction-reversal dips (e.g. 2.3 N -> 5.5 N at extended reach)
            # never latch low and false-trigger in_contact in empty air.
            if at_rest and seg.baseline_force_n is None:
                seg.baseline_force_n = min(fv, max(0.0, contact_abs_n - 1.5))
            in_contact = (
                hw_contact
                or (fv > contact_abs_n)
                or (
                    settled
                    and seg.baseline_force_n is not None
                    and (fv > 4.5)
                    and ((fv - seg.baseline_force_n) > 2.5)
                )
            )
        else:
            in_contact = True

        if in_contact:
            decay = math.exp(-dt_s / 0.15)
            seg.integral_pos_trim_m *= decay
            seg.integral_ori_trim_rad *= decay
        elif settled:
            # Only integrate once waypoint interpolation has finished and arm is nearly settled
            # (eliminates transit windup, coast-past overshoot, and flip velocity spikes!).
            if pos_local_soft:
                seg.integral_pos_trim_m[:] = 0.0
            else:
                err_p = target_p - cur_pos
                k_i = 1.8
                deadband_m = 0.0003
                mass_est = 2.5 if seg.effective_mode == "osc" else 1.0
                for axis in range(3):
                    kp_i = float(kp_pos[axis])
                    if kp_i < 150.0:
                        seg.integral_pos_trim_m[axis] = 0.0
                        continue
                    e_i = float(err_p[axis])
                    if abs(e_i) > deadband_m:
                        k_eff = max(100.0, kp_i * mass_est)
                        max_trim = min(0.015, 18.0 / k_eff)
                        ki_eff = (2.5 * k_i) if (e_i * seg.integral_pos_trim_m[axis] < 0.0) else k_i
                        seg.integral_pos_trim_m[axis] = float(
                            np.clip(seg.integral_pos_trim_m[axis] + ki_eff * e_i * dt_s, -max_trim, max_trim)
                        )

            if ori_local_soft:
                seg.integral_ori_trim_rad[:] = 0.0
            else:
                # Integrate orientation trim in TARGET TOOL FRAME so Tool-Z (tiny-inertia J7 spin)
                # is cleanly decoupled from Tool-X/Y tilt even at 45-90 deg wrist angles!
                R_cur = quat_wxyz_to_rot(st["ee_quat_wxyz"])
                R_tgt = quat_wxyz_to_rot(target_q)
                err_r_tool = R_tgt.T @ orientation_error_world(R_cur, R_tgt)
                k_i_ori_axes = (2.2, 2.2, 6.0)
                deadband_rad = 0.0035  # ~0.20 deg
                inertias = (0.04, 0.04, 0.008) if seg.effective_mode == "osc" else (1.0, 1.0, 1.0)
                max_ang_axes = (0.25, 0.25, 0.50)  # <= 14.3 deg Tool-XY tilt, <= 28.6 deg Tool-Z (J7)
                max_tau_axes = (3.0, 3.0, 2.0)
                for axis in range(3):
                    kp_ri = float(kp_ori[axis])
                    if kp_ri < 50.0:
                        seg.integral_ori_trim_rad[axis] = 0.0
                        continue
                    er_i = float(err_r_tool[axis])
                    if abs(er_i) > deadband_rad:
                        k_eff_r = max(0.5, kp_ri * inertias[axis])
                        max_trim_r = min(max_ang_axes[axis], max_tau_axes[axis] / k_eff_r)
                        ki_r = k_i_ori_axes[axis]
                        if er_i * seg.integral_ori_trim_rad[axis] < 0.0:
                            ki_r *= 3.0
                        seg.integral_ori_trim_rad[axis] = float(
                            np.clip(seg.integral_ori_trim_rad[axis] + ki_r * er_i * dt_s, -max_trim_r, max_trim_r)
                        )

        w_min = np.asarray(self._limits["safety"]["workspace_min_m"], dtype=np.float64)
        w_max = np.asarray(self._limits["safety"]["workspace_max_m"], dtype=np.float64)
        cmd_p = np.clip(target_p + seg.integral_pos_trim_m, w_min, w_max)
        cmd_q = _apply_tool_rotvec_to_quat_wxyz(target_q, seg.integral_ori_trim_rad)
        return cmd_p, cmd_q

    def _step_hybrid_force(self, seg: SegmentState, st: dict[str, Any], dt_s: float, now_ns: int) -> dict[str, Any] | None:
        cfg = seg.config_snapshot
        lim = self._limits["hybrid_force"]
        axis = np.asarray(cfg.force_axis, dtype=np.float64).reshape(3)  # robot-pushing direction
        f_des = float(cfg.force_target_n)
        wrench_w = np.asarray(st["wrench_world_n_nm"], dtype=np.float64)  # env-on-robot
        # Force exerted by robot along ``axis`` equals -dot(axis, F_env_on_robot).
        f_push = float(-np.dot(axis, wrench_w[:3]))

        cur_pos = np.asarray(st["ee_pos_m"], dtype=np.float64)
        if not seg.contact_confirmed and f_push >= 0.5:
            seg.contact_confirmed = True
            seg.contact_anchor_pos = cur_pos.copy()
            seg.admittance_s_m = 0.0  # Reset probe integral at contact anchor to prevent C0 jump!
            seg.contact_start_ns = now_ns
            seg.contact_lost_since_ns = None
        elif seg.contact_confirmed:
            if f_push < 0.2:
                if seg.contact_lost_since_ns is None:
                    seg.contact_lost_since_ns = now_ns
                elif (now_ns - seg.contact_lost_since_ns) >= 250_000_000:
                    if bool(seg.stop_conditions.get("stop_on_contact_lost", False)):
                        seg.guard_events.append("contact_lost")
                        return self.stop_segment(reason="contact_lost")
                    # Contact lost: zero normal feedforward and fall back to gentle re-probe at current TCP
                    # so crossing grooves, hole chamfers, or compliant switches never aborts the segment!
                    seg.contact_confirmed = False
                    seg.contact_start_ns = None
                    seg.contact_lost_since_ns = None
                    seg.admittance_s_m = 0.0
                    seg.probe_anchor_pos = cur_pos.copy()
                    if "contact_lost_reprobe" not in seg.guard_events:
                        seg.guard_events.append("contact_lost_reprobe")
            else:
                seg.contact_lost_since_ns = None

        b = max(1e-3, float(cfg.admittance_damping_ns_m))
        kr = max(0.0, float(cfg.admittance_stiffness_n_m))
        v_max = float(lim["max_admittance_vel_mps"])
        s_max = float(lim["max_admittance_disp_m"])

        if seg.contact_confirmed:
            err = f_des - f_push
            v = float(np.clip((err - kr * seg.admittance_s_m) / b, -v_max, v_max))
            seg.admittance_s_m = float(np.clip(seg.admittance_s_m + v * dt_s, -s_max, s_max))
            ramp = min(1.0, max(0.0, (now_ns - int(seg.contact_start_ns or now_ns)) / 2e8))  # 0.2s ramp
            if seg.contact_lost_since_ns is not None:
                ramp = 0.0
            ff_vec = np.concatenate([axis * (ramp * f_des), np.zeros(3)])
            base_pos = seg.contact_anchor_pos if seg.contact_anchor_pos is not None else cur_pos
        else:
            # Gentle bounded approach along force_axis anchored at MEASURED start TCP (never plunge to waypoint normal!)
            v_probe = min(0.02, v_max)
            seg.admittance_s_m = float(np.clip(seg.admittance_s_m + v_probe * dt_s, -s_max, s_max))
            ff_vec = np.zeros(6, dtype=np.float64)
            base_pos = seg.probe_anchor_pos if seg.probe_anchor_pos is not None else cur_pos

        # Allow optional tangential force + 3D torque feedforward while normal force remains owned by hybrid_force!
        if seg.current_wrench_ff is not None:
            w_extra = np.asarray(seg.current_wrench_ff, dtype=np.float64).reshape(6)
            f_tang = w_extra[:3] - float(np.dot(w_extra[:3], axis)) * axis
            ff_vec = ff_vec + np.concatenate([f_tang, w_extra[3:]])

        wp_reached = False
        if seg.pose_waypoints:
            tang_p, target_q, wp_reached = self._interpolate_pose_waypoints(seg, now_ns)
            # Combine tangential pose trajectory with normal admittance displacement
            tang_delta = tang_p - base_pos
            tang_comp = tang_delta - float(np.dot(tang_delta, axis)) * axis
            cmd_pos = base_pos + tang_comp + seg.admittance_s_m * axis
        elif seg.mode == "custom" and seg.current_pos_target is not None:
            tang_delta = seg.current_pos_target - base_pos
            tang_comp = tang_delta - float(np.dot(tang_delta, axis)) * axis
            cmd_pos = base_pos + tang_comp + seg.admittance_s_m * axis
            target_q = seg.current_quat_target if seg.current_quat_target is not None else _normalize_quat_wxyz(st["ee_quat_wxyz"])
        else:
            cmd_pos = base_pos + seg.admittance_s_m * axis
            target_q = seg.current_quat_target if seg.current_quat_target is not None else _normalize_quat_wxyz(st["ee_quat_wxyz"])

        # Clamp command inside workspace envelope
        w_min = np.asarray(self._limits["safety"]["workspace_min_m"], dtype=np.float64)
        w_max = np.asarray(self._limits["safety"]["workspace_max_m"], dtype=np.float64)
        cmd_pos = np.clip(cmd_pos, w_min, w_max)
        self.device.update_cartesian_target(cmd_pos, target_q, wrench_world_ff=ff_vec, **seg.pending_hybrid_gains)
        seg.pending_hybrid_gains.clear()
        if wp_reached and seg.mode != "custom" and seg.contact_confirmed and seg.contact_lost_since_ns is None:
            final_p, final_q, _ = seg.pose_waypoints[-1]
            diff = final_p - cur_pos
            tang_err = float(np.linalg.norm(diff - float(np.dot(diff, axis)) * axis))
            ori_err = float(np.linalg.norm(orientation_error_world(quat_wxyz_to_rot(st["ee_quat_wxyz"]), quat_wxyz_to_rot(final_q))))
            pos_tol = float(seg.stop_conditions.get("pos_tol_m", 0.005))
            ori_tol = float(seg.stop_conditions.get("ori_tol_rad", 0.05))
            force_tol = max(2.0, 0.35 * f_des)
            ramped = (now_ns - int(seg.contact_start_ns or now_ns)) >= 200_000_000
            if ramped and tang_err <= pos_tol and ori_err <= ori_tol and abs(f_push - f_des) <= force_tol:
                # Force tracking leaves the normal axis free. Only a full pose permits post-move grip.
                return self.stop_segment(reason="target_reached" if np.linalg.norm(diff) <= pos_tol else "force_reached")
        return None

    def _latch_fault(self, reason: str) -> None:
        self._cancel_streaming_gripper()
        self._fault_reason = reason
        self._state_machine = "FAULT"

    def stop_segment(
        self,
        *,
        reason: str = "requested_stop",
        clean_custom_stop: bool = False,
        stop_action_gripper: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        seg = self._active
        if seg is None:
            self._cancel_streaming_gripper()
            stop_info = self.device.stop_graceful()
            return {"stopped": stop_info.get("stopped", True), "stop_trigger": reason, "state": self.sample_state()}

        # Immediately invalidate queued streaming gripper commands BEFORE halting arm (non-blocking).
        self._cancel_streaming_gripper()
        if self._state_machine == "RUNNING":
            self._state_machine = "STOPPING"
        stop_info = self.device.stop_graceful()
        grip_quiesced = self._quiesce_streaming_gripper()
        if not grip_quiesced:
            seg.guard_events.append("gripper_quiesce_timeout")
        g_err = self._pop_grip_error()
        if g_err is not None:
            seg.guard_events.append(f"gripper_error:{g_err}")
            if not seg.error:
                seg.error = g_err
            if reason in ("custom_stop", "target_reached", "force_reached", "requested_stop") or clean_custom_stop:
                reason = "gripper_error"
                clean_custom_stop = False
        if not stop_info.get("stopped", True):
            self._latch_fault(f"stop_failed:{stop_info.get('error')}")
        if stop_info.get("reaction_reason"):
            reason = str(stop_info["reaction_reason"])
            clean_custom_stop = False
            seg.guard_events.append(f"native_reaction:{reason}")
            if reason == "hard_force_guard":
                self._latch_fault("native_hard_force_guard")

        # Optional post-arm gripper action on normal completion (including custom reasons & touch-to-grasp user_force_guard).
        gripper_res: Any = None
        post_st = self.sample_state()
        dq_post = np.asarray(post_st.get("dq") or (), dtype=np.float64)
        arm_at_rest = dq_post.size == 0 or float(np.max(np.abs(dq_post))) <= 0.50
        dual_goal = seg.goal.get("dual_arm") if isinstance(seg.goal.get("dual_arm"), dict) else None
        allow_post_grip = (
            clean_custom_stop
            or reason in ("target_reached", "custom_stop", "user_force_guard")
            or (reason == "settled" and bool(seg.stop_conditions.get("gripper_on_settle", False)))
        )
        want_grip = bool(
            stop_action_gripper
            or seg.goal.get("gripper") is not None
            or (dual_goal is not None and (dual_goal.get("gripper_left") is not None or dual_goal.get("gripper_right") is not None))
        )
        if want_grip and allow_post_grip and not arm_at_rest:
            seg.guard_events.append("post_gripper_skipped_arm_moving")
        if (
            want_grip
            and allow_post_grip
            and arm_at_rest
            and grip_quiesced
            and self._state_machine != "FAULT"
            and self._caps.get("has_gripper", False)
        ):
            if stop_action_gripper:
                if "gripper" in stop_action_gripper:
                    gripper_res = self.device.set_gripper(float(stop_action_gripper["gripper"]))
                else:
                    gripper_res = {}
                    for side in ("left", "right"):
                        if f"gripper_{side}" in stop_action_gripper:
                            w = float(stop_action_gripper[f"gripper_{side}"])
                            if hasattr(self.device, "set_dual_gripper"):
                                gripper_res[side] = self.device.set_dual_gripper(side, w)
                            else:
                                gripper_res[side] = self.device.set_gripper(w)
            elif seg.goal.get("gripper") is not None:
                gripper_res = self.device.set_gripper(float(seg.goal["gripper"]))
            elif dual_goal is not None and (dual_goal.get("gripper_left") is not None or dual_goal.get("gripper_right") is not None):
                gripper_res = {}
                for side in ("left", "right"):
                    if dual_goal.get(f"gripper_{side}") is not None:
                        if hasattr(self.device, "set_dual_gripper"):
                            gripper_res[side] = self.device.set_dual_gripper(side, float(dual_goal[f"gripper_{side}"]))
                        else:
                            gripper_res[side] = self.device.set_gripper(float(dual_goal[f"gripper_{side}"]))

        seg.done = True
        seg.stop_trigger = reason
        if stop_info.get("error"):
            seg.error = str(stop_info["error"])
        self._active = None
        if self._state_machine != "FAULT":
            self._state_machine = "IDLE"
        final_state = self.sample_state() if gripper_res is not None else {**post_st, "machine_state": self._state_machine, "fault": self._fault_reason}

        # Report peak force whenever at least one valid force sample was observed (callers also see force_invalid_samples).
        force_peak = seg.force_peak_n if seg.force_valid_samples > 0 else None

        result = {
            "segment": seg.segment_id,
            "mode": seg.mode,
            "effective_mode": seg.effective_mode,
            "steps_executed": seg.steps_executed,
            "stop_trigger": reason,
            "state": final_state,
            "gripper_result": gripper_res,
            "force_peak_n": force_peak,
            "force_source": self._caps.get("force_source") if self._caps.get("has_ft_sensor") else None,
            "force_valid_samples": seg.force_valid_samples,
            "force_invalid_samples": seg.force_invalid_samples,
            "guard_events": list(seg.guard_events),
            "clamped_fields": list(seg.clamped_fields),
            "error": seg.error,
            "samples": seg.samples,
        }
        return result


__all__ = ["ALL_REAL_MODES", "ActiveControllerConfig", "EngineError", "RealControlEngine"]
