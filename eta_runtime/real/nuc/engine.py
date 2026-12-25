"""Hardware-agnostic NUC real-time supervision & control engine.

Runs with an injectable device adapter and monotonic clock so every mode, gain
slew-rate clamp, workspace check, hybrid force admittance loop, deadman lease
timeout, and fault latch is 100% deterministic in offline unit tests without hardware.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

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
    last_step_ns: int = 0
    steps_executed: int = 0
    force_peak_n: float | None = None
    force_valid_samples: int = 0
    force_invalid_samples: int = 0
    guard_events: list[str] = field(default_factory=list)
    clamped_fields: list[str] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)
    # Hybrid force / admittance internal state
    start_ee_pos: np.ndarray | None = None
    admittance_s_m: float = 0.0
    contact_confirmed: bool = False
    contact_anchor_pos: np.ndarray | None = None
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
    last_sample_id: int = 0
    normal_completion: bool = False
    done: bool = False
    stop_trigger: str | None = None
    error: str | None = None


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
        armed: bool = True,
    ) -> None:
        self.device = device
        self._clock_ns = clock_ns
        self._caps = copy.deepcopy(device.get_capabilities())
        self._dof = int(self._caps["arm_dof"])
        self._limits = self._caps["limits"]
        self._state_machine = "IDLE" if armed else "DISARMED"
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

    def _check_sample_fresh(self, sample_id: int | None, now_ns: int) -> None:
        if sample_id is None:
            return
        ts = self._sample_times.get(int(sample_id))
        if ts is None:
            raise EngineError(f"stale or unknown sample_id {sample_id}")
        age_ms = (now_ns - ts) / 1e6
        max_age_ms = float(self._limits["safety"].get("max_sample_age_ms", 120.0))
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
        if not np.allclose(clipped, val, atol=1e-12):
            clamped_out.append(field_name)
        rate = bounds.get("rate_per_s")
        if prev is not None and dt_s is not None and rate is not None and dt_s > 0.0:
            max_step = float(rate) * float(dt_s)
            slewed = np.clip(clipped, prev - max_step, prev + max_step)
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

        # Same mode (and same custom inner_mode) preserves omitted fields; switching modes/inner_mode resets cleanly.
        target_inner: str | None = None
        if mode == "custom":
            base_inner = base.inner_mode if (base is not None and base.mode == "custom") else None
            target_inner = str(params.get("inner_mode") or base_inner or "cartesian_impedance")
            allowed_inner = set(self._caps.get("custom_inner_modes", ("cartesian_impedance", "osc", "joint_pd")))
            if target_inner not in allowed_inner or target_inner == "custom":
                raise EngineError(f"invalid custom inner_mode {target_inner!r}; allowed={sorted(allowed_inner)}")

        preserve_base = (
            base is not None
            and base.mode == mode
            and (mode != "custom" or base.inner_mode == target_inner)
        )
        cfg = copy.deepcopy(base) if preserve_base else ActiveControllerConfig(mode=mode)
        clamped: list[str] = []

        if mode == "custom":
            cfg.inner_mode = target_inner
            if "rate_hz" in params and params["rate_hz"] is not None:
                rate = float(params["rate_hz"])
                if not math.isfinite(rate) or not (5.0 <= rate <= 100.0):
                    raise EngineError(f"custom rate_hz must be in [5, 100], got {rate}")
                cfg.rate_hz = rate
            gain_mode = target_inner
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
                cfg.kp_pos = [450.0, 450.0, 450.0] if gain_mode == "osc" else [2200.0, 2200.0, 2200.0]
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
                if not math.isfinite(ft) or ft <= 0.0:
                    raise EngineError("force_target_n must be positive finite")
                if strict_bounds and (ft < flim["min"] or ft > flim["max"]):
                    raise EngineError(f"force_target_n {ft} outside [{flim['min']}, {flim['max']}]")
                ft_c = float(np.clip(ft, flim["min"], flim["max"]))
                if ft_c != ft:
                    clamped.append("force_target_n")
                cfg.force_target_n = ft_c
            elif cfg.force_target_n is None:
                cfg.force_target_n = 5.0
            if "admittance_damping_ns_m" in params and params["admittance_damping_ns_m"] is not None:
                ad = float(params["admittance_damping_ns_m"])
                alim = lim["admittance_damping_ns_m"]
                cfg.admittance_damping_ns_m = float(np.clip(ad, alim["min"], alim["max"]))
            if "admittance_stiffness_n_m" in params and params["admittance_stiffness_n_m"] is not None:
                ak = float(params["admittance_stiffness_n_m"])
                alim = lim["admittance_stiffness_n_m"]
                cfg.admittance_stiffness_n_m = float(np.clip(ak, alim["min"], alim["max"]))

        if gain_mode == "joint_traj":
            lo, hi = self._limits["joint_traj"]["relative_dynamics_factor"]
            if "relative_dynamics_factor" in params and params["relative_dynamics_factor"] is not None:
                rdf = float(params["relative_dynamics_factor"])
                if not math.isfinite(rdf):
                    raise EngineError("relative_dynamics_factor must be finite")
                rdf_c = float(np.clip(rdf, lo, hi))
                if rdf_c != rdf:
                    clamped.append("relative_dynamics_factor")
                cfg.relative_dynamics_factor = rdf_c
            else:
                cfg.relative_dynamics_factor = float(np.clip(cfg.relative_dynamics_factor, lo, hi))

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
        now_ns = int(self._clock_ns())
        self._check_sample_fresh(body.get("sample_id"), now_ns)

        # Optional per-call override (auto-rolled back on segment exit because self._config is untouched).
        overrides = dict(body.get("overrides") or {})
        if overrides:
            seg_cfg, clamped = self._build_validated_config(
                {"mode": self._config.mode, **overrides},
                base=self._config,
                strict_bounds=False,
            )
        else:
            seg_cfg, clamped = copy.deepcopy(self._config), []

        state0 = self.sample_state()
        if state0.get("in_reflex"):
            self._latch_fault("robot_in_reflex_before_start")
            raise EngineError("robot is in reflex state; explicit clear_fault required")

        # Pure gripper-only action (zero arm motion)
        goal = dict(body.get("goal") or {})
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
        # Seamless fallback: if caller sends joint waypoints while default mode is cartesian, run joint_traj/joint_pd cleanly.
        if seg_cfg.mode != "custom" and (goal.get("q_target") is not None or goal.get("q_waypoints") is not None):
            if eff_mode in ("osc", "cartesian_impedance", "hybrid_force"):
                eff_mode = "joint_traj"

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
        cur_pos = np.asarray(state0["ee_pos_m"], dtype=np.float64)
        cur_quat = _normalize_quat_wxyz(state0["ee_quat_wxyz"])
        cur_q = np.asarray(state0["q"], dtype=np.float64)

        if goal.get("ee_poses") is not None:
            raw_poses = goal["ee_poses"]
            if not isinstance(raw_poses, list) or not (1 <= len(raw_poses) <= 64):
                raise EngineError("ee_poses must be a list of 1..64 pose targets")
            v_max = float(self._limits["safety"].get("max_linear_vel_mps", 0.30))
            w_max = float(self._limits["safety"].get("max_angular_vel_rad_s", 1.20))
            prev_p = cur_pos.copy()
            prev_q = cur_quat.copy()
            for idx, item in enumerate(raw_poses):
                p = _is_finite_vec(item["pos"], 3, f"ee_poses[{idx}].pos")
                self._validate_workspace_pos(p, f"ee_poses[{idx}].pos")
                q_wxyz = _normalize_quat_wxyz(item["quat_wxyz"], f"ee_poses[{idx}].quat_wxyz") if item.get("quat_wxyz") is not None else cur_quat.copy()
                # Keep nominal waypoint trajectory duration strictly shorter than hard segment deadline
                # while enforcing declared linear/angular velocity ceilings.
                seg_d = float(item["duration_s"]) if item.get("duration_s") is not None else max(0.05, (0.75 * duration_s) / len(raw_poses))
                dist_m = float(np.linalg.norm(p - prev_p))
                ang_rad = float(np.linalg.norm(orientation_error_world(quat_wxyz_to_rot(prev_q), quat_wxyz_to_rot(q_wxyz))))
                min_d = max(0.05, dist_m / max(v_max, 1e-3), ang_rad / max(w_max, 1e-3))
                if seg_d < min_d:
                    seg_d = min_d
                    if "velocity_clamped" not in clamped:
                        clamped.append("velocity_clamped")
                pose_wps.append((p, q_wxyz, seg_d))
                prev_p, prev_q = p, q_wxyz
            total_wp_dur = sum(d for _, _, d in pose_wps)
            if total_wp_dur > duration_s:
                duration_s = min(seg_max_s, max(duration_s, total_wp_dur / 0.85))
        if goal.get("q_target") is not None:
            qt = _is_finite_vec(goal["q_target"], self._dof, "q_target")
            self._validate_joint_pos(qt, "q_target")
            q_wps = [qt]
        elif goal.get("q_waypoints") is not None:
            raw_qs = goal["q_waypoints"]
            if not isinstance(raw_qs, list) or not (1 <= len(raw_qs) <= 64):
                raise EngineError("q_waypoints must be a list of 1..64 joint vectors")
            for idx, q_item in enumerate(raw_qs):
                qv = _is_finite_vec(q_item, self._dof, f"q_waypoints[{idx}]")
                self._validate_joint_pos(qv, f"q_waypoints[{idx}]")
                q_wps.append(qv)

        # Validate FK workspace envelope on joint targets when device exposes kinematics.
        if q_wps and hasattr(self.device, "solve_fk_and_jacobian"):
            for idx, qv in enumerate(q_wps):
                p_fk, _, _ = self.device.solve_fk_and_jacobian(qv)
                self._validate_workspace_pos(p_fk, f"q_waypoints[{idx}].fk_pos")

        if seg_cfg.mode != "custom":
            if eff_mode in ("osc", "cartesian_impedance") and not pose_wps and seg_cfg.wrench_ff is None:
                raise EngineError(f"{eff_mode} requires ee_poses (or wrench_ff)")
            if eff_mode in ("joint_pd", "ik_pd") and not q_wps and not pose_wps:
                raise EngineError(f"{eff_mode} requires q_target, q_waypoints, or ee_poses")

        if eff_mode == "ik_pd" and pose_wps and not q_wps:
            q_seed = cur_q.copy()
            for p_t, q_t, _ in pose_wps:
                q_sol = self._solve_ik(p_t, quat_wxyz_to_rot(q_t), q_seed, seg_cfg)
                q_wps.append(q_sol)
                q_seed = q_sol
        elif eff_mode == "joint_traj" and pose_wps and not q_wps:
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
        deadman_ns = int(float(self._limits["safety"].get("deadman_ms", 200.0)) * 1e6)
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
            start_ns=start_ns,
            deadline_ns=deadline_ns,
            lease_deadline_ns=lease_ns,
            stop_conditions=stop_cond,
            goal=goal,
            pose_waypoints=pose_wps,
            q_waypoints=q_wps,
            last_gains=last_gains,
            last_step_ns=start_ns,
            start_ee_pos=cur_pos.copy(),
            current_pos_target=pose_wps[0][0].copy() if pose_wps else cur_pos.copy(),
            current_quat_target=pose_wps[0][1].copy() if pose_wps else cur_quat.copy(),
            current_q_target=q_wps[0].copy() if q_wps else cur_q.copy(),
            current_wrench_ff=np.asarray(seg_cfg.wrench_ff, dtype=np.float64) if seg_cfg.wrench_ff is not None else None,
            last_sample_id=int(body["sample_id"]) if body.get("sample_id") is not None else 0,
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
    ) -> np.ndarray:
        if not hasattr(self.device, "solve_fk_and_jacobian"):
            raise EngineError("device does not expose solve_fk_and_jacobian for IK")
        jlim = np.asarray(self._caps["joint_limits_rad"], dtype=np.float64)
        j_lo, j_hi = jlim[:, 0] + 0.02, jlim[:, 1] - 0.02
        q = np.clip(q_init.copy(), j_lo, j_hi)
        q_null = np.asarray(cfg.q_null, dtype=np.float64) if cfg.q_null is not None else None
        for _ in range(80):
            p, R, J = self.device.solve_fk_and_jacobian(q)
            ep = target_pos - p
            er = orientation_error_world(R, target_R)
            if float(np.linalg.norm(ep)) < 5e-4 and float(np.linalg.norm(er)) < 3e-3:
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
        pos_err = float(np.linalg.norm(target_pos - p))
        ori_err = float(np.linalg.norm(orientation_error_world(R, target_R)))
        if pos_err > 5e-3 or ori_err > 2e-2:
            raise EngineError(f"IK did not converge (pos_err={pos_err:.4f}m, ori_err={ori_err:.4f}rad)")
        return q

    def renew_lease(self, segment_id: int, *, sample_id: int | None = None) -> dict[str, Any]:
        seg = self._active
        if seg is None or seg.segment_id != int(segment_id) or seg.done:
            raise EngineError(f"no active segment {segment_id} to renew")
        if seg.mode == "custom":
            raise EngineError("custom mode segments must renew lease via update_streaming, not renew_lease")
        now_ns = int(self._clock_ns())
        if now_ns >= seg.lease_deadline_ns:
            reason = "segment_timeout" if now_ns >= seg.deadline_ns else "deadman_timeout"
            res = self.stop_segment(reason=reason)
            self._pending_results.append(res)
            raise EngineError(f"{reason} expired before renew")
        self._check_sample_fresh(sample_id, now_ns)
        if sample_id is not None:
            sid = int(sample_id)
            if sid < seg.last_sample_id:
                raise EngineError(f"non-monotonic sample_id {sid} < {seg.last_sample_id}")
            seg.last_sample_id = sid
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
        if now_ns >= seg.lease_deadline_ns:
            reason = "segment_timeout" if now_ns >= seg.deadline_ns else "deadman_timeout"
            res = self.stop_segment(reason=reason)
            self._pending_results.append(res)
            raise EngineError(f"{reason} expired before update")
        sample_id = body.get("sample_id")
        self._check_sample_fresh(sample_id, now_ns)
        if sample_id is not None:
            sid = int(sample_id)
            if sid < seg.last_sample_id:
                raise EngineError(f"non-monotonic sample_id {sid} < {seg.last_sample_id}")
            seg.last_sample_id = sid

        action = dict(body.get("action") or {})
        if not action:
            raise EngineError("update_streaming requires a non-empty action payload")
        if action.get("stop"):
            seg.normal_completion = True
            res = self.stop_segment(reason=str(action.get("reason") or "custom_stop"))
            return {"stopped": True, "result": res}

        dt_s = max(1e-4, min(0.05, (now_ns - seg.last_step_ns) / 1e9))
        eff = seg.effective_mode
        lim = self._limits.get(eff, {})
        gains_in = action.get("gains") if isinstance(action.get("gains"), dict) else {}
        has_effect = False

        # Merge & slew-limit gains
        kp_pos = kp_ori = damping = kp_joint = kd_joint = None
        if eff in ("osc", "cartesian_impedance", "hybrid_force"):
            if gains_in.get("kp_pos") is not None:
                v = _is_finite_vec(gains_in["kp_pos"], 3, "gains.kp_pos")
                kp_pos = self._clamp_vec_bounds(v, lim["kp_pos"], "kp_pos", seg.clamped_fields, prev=seg.last_gains.get("kp_pos"), dt_s=dt_s)
                seg.last_gains["kp_pos"] = kp_pos
                has_effect = True
            if gains_in.get("kp_ori") is not None:
                v = _is_finite_vec(gains_in["kp_ori"], 3, "gains.kp_ori")
                kp_ori = self._clamp_vec_bounds(v, lim["kp_ori"], "kp_ori", seg.clamped_fields, prev=seg.last_gains.get("kp_ori"), dt_s=dt_s)
                seg.last_gains["kp_ori"] = kp_ori
                has_effect = True
            if gains_in.get("damping") is not None:
                v = _is_finite_vec(gains_in["damping"], 6, "gains.damping")
                damping = self._clamp_vec_bounds(v, lim["damping"], "damping", seg.clamped_fields, prev=seg.last_gains.get("damping"), dt_s=dt_s)
                seg.last_gains["damping"] = damping
                has_effect = True
            if action.get("wrench_ff") is not None:
                if eff == "hybrid_force":
                    raise EngineError("wrench_ff cannot override hybrid_force outer loop; use force_target_n")
                w = _is_finite_vec(action["wrench_ff"], 6, "wrench_ff")
                seg.current_wrench_ff = self._clamp_vec_bounds(w, lim["wrench_ff"], "wrench_ff", seg.clamped_fields)
                has_effect = True
            if action.get("force_target_n") is not None and eff == "hybrid_force":
                ft = float(action["force_target_n"])
                if not math.isfinite(ft) or ft <= 0.0:
                    raise EngineError("force_target_n must be positive finite")
                flim = lim["force_target_n"]
                seg.config_snapshot.force_target_n = float(np.clip(ft, flim["min"], flim["max"]))
                has_effect = True
            if action.get("pos") is not None:
                pos = _is_finite_vec(action["pos"], 3, "pos")
                self._validate_workspace_pos(pos, "custom.pos")
                v_max = float(self._limits["safety"].get("max_linear_vel_mps", 0.30))
                if seg.current_pos_target is not None:
                    delta = pos - seg.current_pos_target
                    dist = float(np.linalg.norm(delta))
                    max_step = v_max * max(dt_s, 0.02)
                    if dist > max_step and dist > 1e-12:
                        pos = seg.current_pos_target + delta * (max_step / dist)
                        if "pos_slew" not in seg.clamped_fields:
                            seg.clamped_fields.append("pos_slew")
                seg.current_pos_target = pos
                has_effect = True
            if action.get("quat_wxyz") is not None:
                seg.current_quat_target = _normalize_quat_wxyz(action["quat_wxyz"], "custom.quat_wxyz")
                has_effect = True
            if eff != "hybrid_force":
                self.device.update_cartesian_target(
                    seg.current_pos_target,
                    seg.current_quat_target,
                    wrench_world_ff=seg.current_wrench_ff,
                    kp_pos=kp_pos,
                    kp_ori=kp_ori,
                    damping=damping,
                )
            elif kp_pos is not None or kp_ori is not None or damping is not None:
                # Forward gain updates cleanly; _step_hybrid_force owns pose + force feedforward.
                if kp_pos is not None:
                    seg.config_snapshot.kp_pos = kp_pos.tolist()
                if kp_ori is not None:
                    seg.config_snapshot.kp_ori = kp_ori.tolist()
                if damping is not None:
                    seg.config_snapshot.damping = damping.tolist()
        elif eff in ("joint_pd", "ik_pd"):
            if gains_in.get("kp_joint") is not None:
                v = _is_finite_vec(gains_in["kp_joint"], self._dof, "gains.kp_joint")
                kp_joint = self._clamp_vec_bounds(v, lim["kp_joint"], "kp_joint", seg.clamped_fields, prev=seg.last_gains.get("kp_joint"), dt_s=dt_s)
                seg.last_gains["kp_joint"] = kp_joint
                has_effect = True
            if gains_in.get("kd_joint") is not None:
                v = _is_finite_vec(gains_in["kd_joint"], self._dof, "gains.kd_joint")
                kd_joint = self._clamp_vec_bounds(v, lim["kd_joint"], "kd_joint", seg.clamped_fields, prev=seg.last_gains.get("kd_joint"), dt_s=dt_s)
                seg.last_gains["kd_joint"] = kd_joint
                has_effect = True
            if action.get("q_target") is not None:
                qt = _is_finite_vec(action["q_target"], self._dof, "q_target")
                self._validate_joint_pos(qt, "custom.q_target")
                seg.current_q_target = qt
                has_effect = True
            elif action.get("q_left") is not None or action.get("q_right") is not None:
                side_dof = self._dof // 2
                cur_q = np.asarray(self._last_state["q"], dtype=np.float64) if self._last_state else seg.current_q_target
                ql = _is_finite_vec(action["q_left"], side_dof, "q_left") if action.get("q_left") is not None else cur_q[:side_dof]
                qr = _is_finite_vec(action["q_right"], side_dof, "q_right") if action.get("q_right") is not None else cur_q[side_dof:]
                qt = np.concatenate([ql, qr])
                self._validate_joint_pos(qt, "custom.q_dual")
                seg.current_q_target = qt
                has_effect = True
            elif action.get("pos") is not None and eff == "ik_pd":
                pos = _is_finite_vec(action["pos"], 3, "pos")
                self._validate_workspace_pos(pos, "custom.pos")
                quat = _normalize_quat_wxyz(action["quat_wxyz"]) if action.get("quat_wxyz") is not None else seg.current_quat_target
                q_seed = np.asarray(self._last_state["q"], dtype=np.float64) if self._last_state else seg.current_q_target
                seg.current_q_target = self._solve_ik(pos, quat_wxyz_to_rot(quat), q_seed, seg.config_snapshot)
                has_effect = True
            self.device.update_joint_target(
                seg.current_q_target,
                kp_joint=kp_joint,
                kd_joint=kd_joint,
            )
        else:
            raise EngineError(f"streaming update unsupported for effective mode {eff!r}")

        if action.get("gripper") is not None and self._caps.get("has_gripper", False):
            has_effect = True
            try:
                self.device.set_gripper(float(action["gripper"]), blocking=False)
            except TypeError:
                self.device.set_gripper(float(action["gripper"]))

        if not has_effect:
            raise EngineError(f"update_streaming action contained no valid control fields for mode {eff!r}")

        # Renew lease anchored at sample timestamp
        anchor_ns = self._sample_times[int(sample_id)] if sample_id is not None else now_ns
        deadman_ns = int(float(self._limits["safety"].get("deadman_ms", 200.0)) * 1e6)
        seg.lease_deadline_ns = max(seg.lease_deadline_ns, min(seg.deadline_ns, anchor_ns + deadman_ns))
        seg.last_step_ns = now_ns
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
        if now_ns >= seg.lease_deadline_ns:
            reason = "segment_timeout" if now_ns >= seg.deadline_ns else "deadman_timeout"
            return self.stop_segment(reason=reason)

        # 2. Sample real hardware state
        st = self.sample_state()
        seg.steps_executed += 1
        seg.samples.append(st)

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

        # 3c. Live measured TCP workspace guard (2 cm hysteresis margin outside configured box)
        ee_cur_g = st.get("ee_pos_m")
        if ee_cur_g is not None and not self._caps.get("dual_arm", False):
            p_cur_g = np.asarray(ee_cur_g, dtype=np.float64).reshape(3)
            w_min_g = np.asarray(self._limits["safety"]["workspace_min_m"], dtype=np.float64) - 0.02
            w_max_g = np.asarray(self._limits["safety"]["workspace_max_m"], dtype=np.float64) + 0.02
            if np.any(p_cur_g < w_min_g) or np.any(p_cur_g > w_max_g):
                seg.guard_events.append(f"workspace_guard:{np.round(p_cur_g, 4).tolist()}")
                return self.stop_segment(reason="workspace_guard")

        # 4. Force accounting & guard (honest null when invalid or unavailable)
        f_norm = st.get("force_norm_n")
        if st.get("wrench_valid") and f_norm is not None and math.isfinite(float(f_norm)):
            fv = float(f_norm)
            seg.force_valid_samples += 1
            seg.force_peak_n = fv if seg.force_peak_n is None else max(seg.force_peak_n, fv)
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
            seg.force_invalid_samples += 1
            if seg.effective_mode == "hybrid_force" or seg.stop_conditions.get("max_force_n") is not None:
                seg.guard_events.append("wrench_invalid")
                return self.stop_segment(reason="wrench_invalid")

        # 5. Built-in trajectory & NUC-local hybrid_force advancement
        if seg.effective_mode == "joint_traj":
            if not st.get("is_in_control", True):
                if seg.q_waypoints and st.get("q") is not None:
                    q_tol = max(0.03, float(seg.stop_conditions.get("q_tol_rad", 0.02)))
                    q_err = float(np.max(np.abs(seg.q_waypoints[-1] - np.asarray(st["q"], dtype=np.float64))))
                    if q_err > q_tol:
                        seg.guard_events.append(f"premature_motion_exit:q_err={q_err:.4f}rad")
                        return self.stop_segment(reason="motion_aborted")
                seg.normal_completion = True
                return self.stop_segment(reason="target_reached")
            return None

        if seg.effective_mode == "hybrid_force":
            # Runs both for built-in hybrid_force and custom(inner_mode="hybrid_force")
            hf_stop = self._step_hybrid_force(seg, st, dt_s, now_ns)
            if hf_stop is not None:
                return self.stop_segment(reason=hf_stop)
        elif seg.mode != "custom":
            if seg.effective_mode in ("osc", "cartesian_impedance") and seg.pose_waypoints:
                target_p, target_q, reached = self._interpolate_pose_waypoints(seg, now_ns)
                cmd_p, cmd_q = self._apply_outer_integral_trim(seg, st, target_p, target_q, reached, dt_s)
                self.device.update_cartesian_target(cmd_p, cmd_q, wrench_world_ff=seg.current_wrench_ff)
                final_p, final_q, _ = seg.pose_waypoints[-1]
                pos_tol = float(seg.stop_conditions.get("pos_tol_m", 0.0015))
                ori_tol = float(seg.stop_conditions.get("ori_tol_rad", 0.015))
                pos_err = float(np.linalg.norm(final_p - np.asarray(st["ee_pos_m"], dtype=np.float64)))
                ori_err = float(np.linalg.norm(orientation_error_world(quat_wxyz_to_rot(st["ee_quat_wxyz"]), quat_wxyz_to_rot(final_q))))
                dq_norm = float(np.linalg.norm(np.asarray(st.get("dq") or [0.0], dtype=np.float64)))
                if (reached or len(seg.pose_waypoints) == 1) and pos_err <= pos_tol and ori_err <= ori_tol and dq_norm <= 0.10:
                    seg.normal_completion = True
                    return self.stop_segment(reason="target_reached")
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
                        seg.normal_completion = True
                        return self.stop_segment(reason="target_reached")
                self.device.update_joint_target(q_t)

        if not st.get("is_in_control", True):
            seg.guard_events.append("unexpected_motion_exit")
            return self.stop_segment(reason="motion_aborted")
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

    def _step_hybrid_force(self, seg: SegmentState, st: dict[str, Any], dt_s: float, now_ns: int) -> str | None:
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
                elif (now_ns - seg.contact_lost_since_ns) >= 150_000_000:
                    # Contact lost after engagement: stop cleanly instead of pushing feedforward into free air.
                    seg.contact_confirmed = False
                    seg.guard_events.append("contact_lost")
                    return "contact_lost"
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
            ff_vec = np.concatenate([axis * (ramp * f_des), np.zeros(3)])
            base_pos = seg.contact_anchor_pos if seg.contact_anchor_pos is not None else cur_pos
        else:
            # Gentle bounded approach anchored strictly at segment start pose (never jump to far waypoint on tick 1).
            v_probe = min(0.02, v_max)
            seg.admittance_s_m = float(np.clip(seg.admittance_s_m + v_probe * dt_s, -s_max, s_max))
            ff_vec = np.zeros(6, dtype=np.float64)
            base_pos = seg.start_ee_pos if seg.start_ee_pos is not None else cur_pos

        if seg.pose_waypoints:
            tang_p, target_q, _ = self._interpolate_pose_waypoints(seg, now_ns)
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
        self.device.update_cartesian_target(
            cmd_pos,
            target_q,
            wrench_world_ff=ff_vec,
            kp_pos=cfg.kp_pos,
            kp_ori=cfg.kp_ori,
            damping=cfg.damping,
        )
        return None

    def _latch_fault(self, reason: str) -> None:
        self._fault_reason = reason
        self._state_machine = "FAULT"

    def stop_segment(self, *, reason: str = "requested_stop") -> dict[str, Any]:
        seg = self._active
        if seg is None:
            stop_info = self.device.stop_graceful()
            return {"stopped": stop_info.get("stopped", True), "stop_trigger": reason, "state": self.sample_state()}

        if self._state_machine == "RUNNING":
            self._state_machine = "STOPPING"
        stop_info = self.device.stop_graceful()
        if not stop_info.get("stopped", True):
            self._latch_fault(f"stop_failed:{stop_info.get('error')}")
        if stop_info.get("reaction_reason"):
            reason = str(stop_info["reaction_reason"])
            seg.guard_events.append(f"native_reaction:{reason}")
            if reason == "hard_force_guard":
                self._latch_fault("native_hard_force_guard")

        # Optional post-arm gripper action ONLY when target actually finished normally (NEVER on abort/timeout/reaction/fault!)
        gripper_res = None
        if (
            seg.goal.get("gripper") is not None
            and seg.normal_completion
            and not stop_info.get("reaction_reason")
            and self._state_machine != "FAULT"
            and self._caps.get("has_gripper", False)
        ):
            gripper_res = self.device.set_gripper(float(seg.goal["gripper"]))

        self._active = None
        if self._state_machine != "FAULT":
            self._state_machine = "IDLE"
        final_state = self.sample_state()
        seg.done = True
        seg.stop_trigger = reason
        seg.error = stop_info.get("error")

        # Only report force_peak_n when we have valid force samples and no sensor dropout
        force_peak = seg.force_peak_n if (seg.force_valid_samples > 0 and seg.force_invalid_samples == 0) else None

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
