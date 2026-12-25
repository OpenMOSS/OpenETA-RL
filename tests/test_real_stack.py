"""Comprehensive offline unit & loopback E2E tests for the real-robot runtime & unified robot_sdk."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
from PIL import Image

import eta_runtime.control_v1 as sdk
from eta_runtime.control_v1 import control_math
from eta_runtime.control_v1.vision import Frame, load_all, load_capture, project_check, triangulate
from eta_runtime.real.nuc.engine import EngineError, RealControlEngine
from eta_runtime.real.nuc.fr3 import FR3_DEFAULT_LIMITS, FR3_JOINT_LIMITS_RAD, FR3_JOINT_NAMES, FR3_Q_HOME_RAD, ROBOTIQ_2F85_DEFAULT_GEOMETRY
from eta_runtime.real.nuc.server import NucControlServer
from eta_runtime.real.pc2.backend import RealRobotBackend
from eta_runtime.real.pc2.client import NucControlClient
from eta_runtime.real.pc2.contracts import build_real_robot_spec, build_real_robot_system_prompt, build_real_tool_schemas
from eta_runtime.real.pc2.mcp_server import build_real_mcp_server
from eta_runtime.real.wire import WireError, decode_message, encode_message, make_request


# ---------------------------------------------------------------------------
# Helpers & Fake Hardware Device
# ---------------------------------------------------------------------------


def _write_test_capture(
    obs_dir: Path,
    capture_id: str,
    *,
    camera: str,
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsic: list[list[float]],
    transform_4x4: list[list[float]],
    pixel_origin: str | None = "corner",
    camera_frame_target: str = "world",
    near_m: float = 0.05,
) -> Path:
    cap_dir = obs_dir / capture_id
    cap_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(cap_dir / f"{camera}_rgb.png")
    np.save(cap_dir / f"{camera}_depth.npy", depth.astype(np.float32), allow_pickle=False)
    convention: dict[str, Any] = {"axes": "opencv", "depth": "metric_axial_z_m", "invalid_depth": "nan", "camera_frame_target": camera_frame_target}
    if pixel_origin is not None:
        convention["pixel_origin"] = pixel_origin
    transform_key = "camera_to_base" if camera_frame_target == "base" else "camera_to_world"
    manifest = {
        "capture_id": capture_id,
        "step": 0,
        "convention": convention,
        "base_to_world": {"arm": np.eye(4).tolist()},
        "cameras": {
            camera: {
                "wh": [int(rgb.shape[1]), int(rgb.shape[0])],
                "intrinsic": intrinsic,
                transform_key: transform_4x4,
                "near_m": near_m,
                "rgb_path": f"obs/{capture_id}/{camera}_rgb.png",
                "depth_path": f"obs/{capture_id}/{camera}_depth.npy",
            }
        },
    }
    (cap_dir / "cameras.json").write_text(json.dumps(manifest), encoding="utf-8")
    return cap_dir


class FakeFR3Device:
    """Deterministic fake FR3 hardware device with spring contact & full telemetry recording."""

    def __init__(self, *, has_ft_sensor: bool = True, dual_arm: bool = False) -> None:
        self.has_ft_sensor = has_ft_sensor
        self.dual_arm = dual_arm
        self.dof = 12 if dual_arm else 7
        self.q = np.array(FR3_Q_HOME_RAD if not dual_arm else [0.0] * 12, dtype=np.float64)
        self.dq = np.zeros(self.dof, dtype=np.float64)
        self.ee_pos = np.array([0.45, 0.0, 0.35], dtype=np.float64)
        self.ee_quat = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        self.gripper_width = 0.085
        self.gripper_target: float | None = None
        self.wrench_world = np.zeros(6, dtype=np.float64)
        self.wrench_valid = True
        self.in_reflex = False
        self.is_in_control = False
        self.started_calls: list[tuple[str, dict[str, Any]]] = []
        self.updated_cartesian: list[dict[str, Any]] = []
        self.updated_joint: list[dict[str, Any]] = []
        self.stop_calls: int = 0
        self.recover_calls: int = 0
        self.spring_z_m: float | None = None
        self.spring_k_n_m: float = 500.0
        self.auto_finish_joint_traj_after: int = 2
        self._jt_ticks: int = 0

    def get_capabilities(self) -> dict[str, Any]:
        if self.dual_arm:
            return {
                "protocol": 1,
                "environment_kind": "real_hardware",
                "robot": "AgileX Piper Dual-Arm",
                "embodiment_id": "piper_dual",
                "dual_arm": True,
                "arm_dof": 12,
                "backend": "piper",
                "world_frame": "world",
                "arms": {
                    "left": {"base_to_world": np.eye(4).tolist(), "joint_limits_rad": [[-2.5, 2.5]] * 6},
                    "right": {"base_to_world": np.eye(4).tolist(), "joint_limits_rad": [[-2.5, 2.5]] * 6},
                },
                "joint_limits_rad": [[-2.5, 2.5]] * 12,
                "default_mode": "joint_traj",
                "modes": ["joint_traj", "joint_pd", "custom"],
                "custom_inner_modes": ["joint_pd"],
                "has_gripper": True,
                "has_ft_sensor": False,
                "limits": {
                    "joint_traj": {"segment_max_s": 20.0, "relative_dynamics_factor": [0.1, 0.8]},
                    "joint_pd": {
                        "kp_joint": {"min": [0.0] * 12, "max": [300.0] * 12, "rate_per_s": 500.0},
                        "kd_joint": {"min": [0.0] * 12, "max": [50.0] * 12, "rate_per_s": 100.0},
                        "segment_max_s": 20.0,
                    },
                    "safety": {
                        "max_delta_tau_nm_per_ms": 1.0,
                        "hard_force_abort_n": 35.0,
                        "workspace_min_m": [-0.8, -0.8, 0.0],
                        "workspace_max_m": [0.8, 0.8, 1.5],
                        "deadman_ms": 200.0,
                    },
                },
            }
        return {
            "protocol": 1,
            "environment_kind": "real_hardware",
            "robot": "Franka Research 3 (7-DoF)",
            "embodiment_id": "fr3_robotiq_2f85",
            "dual_arm": False,
            "arm_dof": 7,
            "backend": "franky",
            "franky_version": "2.1.0",
            "blocked_buggy_paths": [],
            "realtime_loop_hz": 1000.0,
            "outer_policy_loop_hz": 50.0,
            "joint_names": list(FR3_JOINT_NAMES),
            "joint_limits_rad": [list(p) for p in FR3_JOINT_LIMITS_RAD],
            "q_home_rad": list(FR3_Q_HOME_RAD),
            "world_frame": "franka_base",
            "base_to_world": np.eye(4).tolist(),
            "default_mode": "joint_traj",
            "modes": ["joint_traj", "osc", "cartesian_impedance", "ik_pd", "joint_pd", "hybrid_force", "custom"],
            "custom_inner_modes": ["osc", "cartesian_impedance", "joint_pd", "ik_pd", "hybrid_force"],
            "supports_anisotropic_6d_gains": True,
            "supports_local_frame_compliance": True,
            "supports_wrench_feedforward": True,
            "supports_per_call_gain_override": True,
            "has_gripper": True,
            "gripper_geometry": ROBOTIQ_2F85_DEFAULT_GEOMETRY,
            "has_ft_sensor": self.has_ft_sensor,
            "force_source": "franka_O_F_ext_hat_K" if self.has_ft_sensor else None,
            "force_sign_convention": "env_on_robot_in_world" if self.has_ft_sensor else None,
            "load_configured": True,
            "limits": {k: dict(v) for k, v in FR3_DEFAULT_LIMITS.items()},
        }

    def read_state(self) -> dict[str, Any]:
        if self.is_in_control and self.started_calls and self.started_calls[-1][0] == "joint_traj":
            self._jt_ticks += 1
            if self._jt_ticks >= self.auto_finish_joint_traj_after:
                self.is_in_control = False
        if self.spring_z_m is not None:
            pen = max(0.0, self.spring_z_m - float(self.ee_pos[2]))
            # Pushing down into table -> +fz env-on-robot reaction
            self.wrench_world = np.array([0.0, 0.0, self.spring_k_n_m * pen, 0.0, 0.0, 0.0], dtype=np.float64)
        f_norm = float(np.linalg.norm(self.wrench_world[:3])) if (self.has_ft_sensor and self.wrench_valid) else None
        return {
            "q": self.q.tolist(),
            "dq": self.dq.tolist(),
            "q_d": self.q.tolist(),
            "tau_J_nm": [0.0] * self.dof,
            "tau_ext_hat_nm": [0.0] * self.dof,
            "ee_pos_m": self.ee_pos.tolist(),
            "ee_quat_wxyz": self.ee_quat.tolist(),
            "wrench_world_n_nm": self.wrench_world.tolist() if (self.has_ft_sensor and self.wrench_valid) else None,
            "force_norm_n": f_norm,
            "wrench_valid": self.wrench_valid if self.has_ft_sensor else False,
            "contact_flags": {"joint_collision": [False] * self.dof, "cartesian_collision": [False] * 6},
            "in_reflex": self.in_reflex,
            "is_in_control": self.is_in_control,
            "gripper_width_m": self.gripper_width,
            "gripper_target_width_m": self.gripper_target,
            "gripper_object_detected": False,
        }

    def start_joint_waypoints(self, q_waypoints: Sequence[Sequence[float]], **kwargs: Any) -> None:
        self.started_calls.append(("joint_traj", {"q_waypoints": q_waypoints, **kwargs}))
        self.q = np.asarray(q_waypoints[-1], dtype=np.float64)
        self.is_in_control = True
        self._jt_ticks = 0

    def start_cartesian_tracker(self, **kwargs: Any) -> None:
        self.started_calls.append(("cartesian", kwargs))
        self.is_in_control = True

    def update_cartesian_target(self, pos_world: Sequence[float], quat_wxyz: Sequence[float], **kwargs: Any) -> None:
        self.ee_pos = np.asarray(pos_world, dtype=np.float64).copy()
        self.ee_quat = np.asarray(quat_wxyz, dtype=np.float64).copy()
        self.updated_cartesian.append({"pos": self.ee_pos.tolist(), "quat": self.ee_quat.tolist(), **kwargs})

    def start_joint_tracker(self, **kwargs: Any) -> None:
        self.started_calls.append(("joint", kwargs))
        self.is_in_control = True

    def update_joint_target(self, q_target: Sequence[float], **kwargs: Any) -> None:
        self.q = np.asarray(q_target, dtype=np.float64).copy()
        self.updated_joint.append({"q": self.q.tolist(), **kwargs})

    def set_gripper(self, width_m: float) -> dict[str, Any]:
        self.gripper_target = float(width_m)
        # Simulate slight physical offset so target != measured is verified!
        self.gripper_width = max(0.0, float(width_m) - 0.001)
        return {"gripper_width_m": self.gripper_width, "gripper_target_width_m": self.gripper_target}

    def stop_graceful(self, timeout_s: float = 2.5) -> dict[str, Any]:
        self.stop_calls += 1
        self.is_in_control = False
        return {"stopped": True, "reaction_reason": None, "error": None}

    def recover_explicit(self) -> None:
        self.recover_calls += 1
        self.in_reflex = False


# ---------------------------------------------------------------------------
# 1. Geometry, Vision, 2F-85 & Coordinate Regressions
# ---------------------------------------------------------------------------


def test_piper_38_8mm_axial_z_bug_and_tilted_plane_regression(tmp_path: Path):
    """Exact Piper call_001 regression: axial-Z unprojection vs unit-ray*Z (38.834 mm) & tilted plane."""
    K = [[680.634, 0.0, 483.30375], [0.0, 680.634, 244.908], [0.0, 0.0, 1.0]]
    T_c2w = [
        [0.9997971784750299, -0.00598800477138082, 0.019228773029683427, 0.016635770694639007],
        [-0.018005570847881718, -0.6934945903729126, 0.7202368031015548, -0.45625397983355154],
        [0.009022268662097795, -0.720436948609914, -0.6934617521866832, 1.3829401506283379],
        [0.0, 0.0, 0.0, 1.0],
    ]
    rgb = np.zeros((540, 960, 3), dtype=np.uint8)
    depth = np.full((540, 960), np.nan, dtype=np.float32)
    samples = [
        ((345, 118), 1.048, [-0.174186, 0.437353, 0.794501], 38.834),
        ((345, 252), 0.837, [-0.136753, 0.143161, 0.794258], 17.034),
        ((300, 200), 0.905, [-0.208623, 0.240885, 0.795704], 33.931),
    ]
    for (u, v), z, _, _ in samples:
        depth[v, u] = z
    obs_dir = tmp_path / "obs"
    _write_test_capture(
        obs_dir, "call_001", camera="external", rgb=rgb, depth=depth,
        intrinsic=K, transform_4x4=T_c2w, pixel_origin="corner", camera_frame_target="world",
    )

    f = load_capture("external", "call_001", obs_dir=obs_dir)
    u_batch = sdk.unproject_capture("call_001", "external", [uv for uv, *_ in samples], normalized=False, obs_dir=obs_dir)

    for idx, ((u, v), z, expected_xyz, expected_bug_mm) in enumerate(samples):
        p_sdk = f.at(u, v, radius=0)
        assert p_sdk is not None
        np.testing.assert_allclose(p_sdk, expected_xyz, atol=2e-6)
        np.testing.assert_allclose(u_batch["world_pos_m"][idx], expected_xyz, atol=2e-6)

        origin, unit_dir = f.ray(u, v)
        err_mm = float(np.linalg.norm((origin + unit_dir * z) - p_sdk) * 1000.0)
        assert err_mm == pytest.approx(expected_bug_mm, abs=0.05)

        proj = f.project(p_sdk, radius=0)
        np.testing.assert_allclose(proj["uv"], [u, v], atol=1e-9)
        assert proj["pred_depth_m"] == pytest.approx(z, abs=1e-6)

    p_tbl = f.intersect_plane(345, 252, [0.0219, 0.0203, 1.0, 0.7654])
    assert p_tbl[2] == pytest.approx(0.7654 - 0.0219 * p_tbl[0] - 0.0203 * p_tbl[1], abs=1e-9)
    assert 0.75 < p_tbl[2] < 0.78


def test_fr3_frame_foreground_protection_nan_honesty_crop_zoom_and_triangulation(tmp_path: Path):
    """FR3 Frame.at() preserves 0.50m foreground against 0.70m background, returns None on NaN, and triangulates."""
    K = [[600.0, 0.0, 16.0], [0.0, 600.0, 16.0], [0.0, 0.0, 1.0]]
    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    depth = np.full((32, 32), 0.70, dtype=np.float32)
    depth[10, 12] = 0.50
    depth[20, 20] = np.nan

    obs_dir = tmp_path / "obs"
    _write_test_capture(
        obs_dir, "call_001", camera="wrist", rgb=rgb, depth=depth,
        intrinsic=K, transform_4x4=np.eye(4).tolist(),
        pixel_origin="center", camera_frame_target="base", near_m=0.20,
    )
    f = load_capture("wrist", "call_001", obs_dir=obs_dir)

    p_fg = f.at(12.0, 10.0, radius=1)
    assert p_fg is not None and p_fg[2] == pytest.approx(0.50, abs=1e-6)
    assert p_fg[0] == pytest.approx((12.0 - 16.0) * 0.50 / 600.0, abs=1e-7)
    assert f.at(20, 20, radius=1) is None

    roi = f.crop_region((8, 6, 20, 18), 3)  # positional zoom must work as documented in prompt
    pts_box = f.points((8, 6, 20, 18), np.ones((32, 32), dtype=bool), step=2)  # positional box/mask
    assert pts_box.shape[1] == 3 and pts_box.shape[0] > 0
    assert roi.to_native((13, 13)) == (12, 10)
    np.testing.assert_allclose(roi.at(13, 13, radius=1), p_fg, atol=1e-7)
    out_png = tmp_path / "zoom_grid.png"
    roi.overlay_grid(step=4).save(out_png)
    assert out_png.is_file() and Image.open(out_png).size == (36, 36)

    # Multi-view triangulation + project_check
    T2 = np.eye(4)
    T2[:3, 3] = [0.20, 0.0, 0.0]
    f2 = Frame(
        capture_id="call_001", camera="aux", rgb=rgb, depth=depth,
        intrinsic=np.array(K), camera_to_world=T2, pixel_offset=0.0,
        near_m=0.2, far_m=3.0, base_to_world={"arm": np.eye(4)}, manifest={},
    )
    p_true = np.array([0.05, -0.02, 0.60])
    uv1 = f.project(p_true)["uv"]
    uv2 = f2.project(p_true)["uv"]
    tri = triangulate(f, uv1, f2, uv2)
    np.testing.assert_allclose(tri["point_m"], p_true, atol=1e-9)
    assert tri["skew_gap_m"] < 1e-9

    chk = project_check({"pt": p_fg}, capture_id="call_001", obs_dir=obs_dir, save_path=tmp_path / "check.png")
    assert Path(chk["saved_path"]).is_file()


def test_manifest_missing_pixel_origin_fails_closed(tmp_path: Path):
    obs_dir = tmp_path / "obs"
    _write_test_capture(
        obs_dir, "call_001", camera="external",
        rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        depth=np.ones((16, 16), dtype=np.float32),
        intrinsic=np.eye(3).tolist(), transform_4x4=np.eye(4).tolist(),
        pixel_origin=None,
    )
    with pytest.raises(ValueError, match="pixel_origin"):
        load_capture("external", "call_001", obs_dir=obs_dir, strict_manifest=True)


def test_robotiq_2f85_bounds_width_table_quat_and_wrench_sign():
    """Verify 2F-85 4-bar linkage +18.94mm elongation, width_table, quat/rpy, and O_F_ext_hat_K lever arm."""
    b_open = sdk.gripper_world_bounds([0.5, 0.0, 0.300], [0.0, 1.0, 0.0, 0.0], 0.085, ROBOTIQ_2F85_DEFAULT_GEOMETRY)
    b_30mm = sdk.gripper_world_bounds([0.5, 0.0, 0.300], [0.0, 1.0, 0.0, 0.0], 0.030, ROBOTIQ_2F85_DEFAULT_GEOMETRY)
    b_closed = sdk.gripper_world_bounds([0.5, 0.0, 0.300], [0.0, 1.0, 0.0, 0.0], 0.000, ROBOTIQ_2F85_DEFAULT_GEOMETRY)

    assert b_open["distal_tip_center_world_m"][2] == pytest.approx(0.300 - 0.0851, abs=1e-4)
    assert b_30mm["distal_tip_center_world_m"][2] == pytest.approx(0.300 - 0.1020, abs=1e-4)
    assert b_closed["distal_tip_center_world_m"][2] == pytest.approx(0.300 - 0.1040, abs=1e-4)
    assert abs(b_30mm["pad_centers_world_m"][1][0] - b_30mm["pad_centers_world_m"][0][0]) == pytest.approx(0.030, abs=1e-4)

    # width_table kinematics
    wt_geo = {
        **ROBOTIQ_2F85_DEFAULT_GEOMETRY,
        "kinematic_model": "width_table",
        "samples": [
            {"width_m": 0.0, "pad_poses_tcp": [{"pos": [0.0, 0.0, 0.086]}, {"pos": [0.0, 0.0, 0.086]}], "tip_center_tcp_m": [0.0, 0.0, 0.104]},
            {"width_m": 0.085, "pad_poses_tcp": [{"pos": [-0.0425, 0.0, 0.067]}, {"pos": [0.0425, 0.0, 0.067]}], "tip_center_tcp_m": [0.0, 0.0, 0.085]},
        ],
    }
    b_mid = sdk.gripper_world_bounds([0.5, 0.0, 0.300], [0.0, 1.0, 0.0, 0.0], 0.0425, wt_geo)
    assert b_mid is not None and b_mid["distal_tip_center_world_m"][2] == pytest.approx(0.300 - 0.0945, abs=1e-4)

    # wxyz <-> xyzw <-> rpy
    for rpy in [(0.3, -0.4, 1.2), (-2.8, 0.15, -1.5), (3.14159265, 0.0, 0.785398)]:
        q_wxyz = control_math.rpy_xyz_to_quat_wxyz(rpy)
        q_xyzw = control_math.quat_wxyz_to_xyzw(q_wxyz)
        np.testing.assert_allclose(control_math.quat_wxyz_from_xyzw(q_xyzw), q_wxyz, atol=1e-12)
        np.testing.assert_allclose(control_math.quat_wxyz_to_rpy_xyz(q_wxyz), rpy, atol=1e-12)

    # O_F_ext_hat_K sign + 0.1 m lever arm: robot pushes -Z (F_O=[0,0,-10]) at K=(0.1,0,0) relative to P=(0,0,0)
    # r x F = (0.1, 0, 0) x (0, 0, -10) = (0, +1.0, 0); flipping sign -> F_W=(0,0,+10), M_W=(0,-1.0,0)
    w_world = control_math.wrench_base_to_world(
        [0.0, 0.0, -10.0, 0.0, 0.0, 0.0],
        np.eye(4),
        robot_on_env_sign=True,
        p_base_src_m=[0.1, 0.0, 0.0],
        p_base_dst_m=[0.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(w_world, [0.0, 0.0, 10.0, 0.0, -1.0, 0.0], atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Wire Protocol, Engine Safety Envelope, Deadman, Hybrid Force & Import Purity
# ---------------------------------------------------------------------------


def test_wire_protocol_rejects_nonfinite_duplicate_and_oversized():
    with pytest.raises(WireError):
        encode_message({"v": 1, "x": float("nan")})
    with pytest.raises(WireError):
        decode_message(b'{"v":1,"a":1,"a":2}\n')
    with pytest.raises(WireError):
        decode_message(b'{"v":1,"x":Infinity}\n')
    with pytest.raises(WireError):
        decode_message(b'{"v":1,"s":"' + b"a" * 70000 + b'"}\n')
    raw = encode_message(make_request(op="state", session="abc", seq=1))
    assert decode_message(raw)["op"] == "state"


def test_engine_modes_zero_stiffness_compliance_slew_clamp_workspace_and_rollback():
    t_ns = [1_000_000_000]
    dev = FakeFR3Device()
    eng = RealControlEngine(dev, clock_ns=lambda: t_ns[0], armed=True)

    # 1. Zero stiffness allowed on a compliant axis (zero nanny restrictions!)
    rep = eng.configure({"mode": "cartesian_impedance", "kp_pos": [0.0, 1200.0, 1200.0], "use_local_frame": True})
    assert rep["active_controller"]["kp_pos"] == [0.0, 1200.0, 1200.0]
    assert rep["active_controller"]["use_local_frame"] is True

    # 2. Out-of-workspace target rejected BEFORE calling device.start_*
    before_starts = len(dev.started_calls)
    with pytest.raises(EngineError, match="outside workspace"):
        eng.start_segment(1, {"goal": {"ee_poses": [{"pos": [2.0, 0.0, 0.35]}]}})
    assert len(dev.started_calls) == before_starts

    # 3. Per-call gain override applies during segment and rolls back cleanly afterward
    eng.start_segment(
        2,
        {
            "goal": {"ee_poses": [{"pos": [0.46, 0.0, 0.35]}]},
            "overrides": {"kp_pos": [200.0, 200.0, 200.0]},
            "duration_s": 1.0,
        },
    )
    assert dev.started_calls[-1][1]["kp_pos"] == [200.0, 200.0, 200.0]
    eng.stop_segment(reason="done")
    assert eng.get_capabilities()["active_controller"]["kp_pos"] == [0.0, 1200.0, 1200.0]

    # 4. Live gain slew-rate clamping in custom mode
    eng.configure({"mode": "custom", "inner_mode": "osc", "kp_pos": [100.0, 100.0, 100.0], "rate_hz": 50.0})
    eng.start_segment(3, {"goal": {"custom_goal": {}}, "duration_s": 2.0})
    t_ns[0] += 5_000_000  # 5 ms -> osc rate_per_s=800 -> max step = 4.0
    eng.update_streaming(3, {"action": {"pos": [0.45, 0.0, 0.35], "gains": {"kp_pos": [500.0, 100.0, 100.0]}}})
    assert dev.updated_cartesian[-1]["kp_pos"][0] == pytest.approx(104.0, abs=1e-6)
    eng.stop_segment(reason="done")


def test_engine_deadman_force_guard_reflex_latch_and_hybrid_force():
    t_ns = [1_000_000_000]
    dev = FakeFR3Device()
    eng = RealControlEngine(dev, clock_ns=lambda: t_ns[0], armed=True)

    # 1. Deadman timeout at exactly 200 ms (199 ms still alive, 200 ms stops)
    eng.configure({"mode": "osc"})
    eng.start_segment(1, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}, "duration_s": 5.0})
    t_ns[0] += 199_000_000
    assert eng.step_supervision() is None
    t_ns[0] += 1_000_000
    res = eng.step_supervision()
    assert res is not None and res["stop_trigger"] == "deadman_timeout"

    # 2. Diagonal 3-4-5 force guard (5.0 N)
    eng.start_segment(2, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}, "duration_s": 5.0, "stop_conditions": {"max_force_n": 5.0}})
    dev.wrench_world = np.array([3.0, -4.0, 0.0, 0.0, 0.0, 0.0])
    t_ns[0] += 10_000_000
    res2 = eng.step_supervision()
    assert res2 is not None and res2["stop_trigger"] == "user_force_guard"
    assert res2["force_peak_n"] == pytest.approx(5.0, abs=1e-6)

    # 3. Hardware reflex latches FAULT with zero auto-replay; requires explicit clear_fault + arm
    dev.wrench_world = np.zeros(6)
    eng.start_segment(3, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}, "duration_s": 5.0})
    dev.in_reflex = True
    t_ns[0] += 10_000_000
    res3 = eng.step_supervision()
    assert res3 is not None and res3["stop_trigger"] == "hardware_reflex"
    assert eng.machine_state == "FAULT"
    assert dev.recover_calls == 0
    with pytest.raises(EngineError):
        eng.start_segment(4, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}})
    eng.clear_fault(recover_hardware=True)
    assert dev.recover_calls == 1 and eng.machine_state == "DISARMED"
    eng.arm()
    assert eng.machine_state == "IDLE"

    # 4. Hybrid force admittance on synthetic spring table at z = 0.34m
    dev.ee_pos = np.array([0.45, 0.0, 0.335])  # 5mm penetration -> 2.5 N < 10 N target
    dev.spring_z_m = 0.340
    dev.spring_k_n_m = 500.0
    eng.configure({"mode": "hybrid_force", "force_axis": "-z", "force_target_n": 10.0, "admittance_damping_ns_m": 100.0})
    eng.start_segment(5, {"goal": {}, "duration_s": 5.0})
    z0 = float(dev.ee_pos[2])
    t_ns[0] += 10_000_000
    eng.step_supervision()
    # f_push (2.5 N) < f_des (10 N) -> pushes further along -z (z decreases)
    assert dev.ee_pos[2] < z0
    # Now over-pressed (z=0.30 -> 20 N > 10 N) -> retreats (+z)
    dev.ee_pos[2] = 0.300
    t_ns[0] += 10_000_000
    eng.step_supervision()
    assert dev.updated_cartesian[-1]["pos"][2] > dev.updated_cartesian[-2]["pos"][2] or dev.ee_pos[2] > 0.300
    eng.stop_segment(reason="done")


def test_nuc_modules_import_without_heavy_dependencies():
    probe = (
        "import sys; "
        "import eta_runtime.real.wire, eta_runtime.real.nuc.engine, "
        "eta_runtime.real.nuc.server, eta_runtime.real.nuc.fr3; "
        "bad = [m for m in ('torch', 'mujoco', 'mcp', 'scipy', 'PIL', 'pydantic') if m in sys.modules]; "
        "assert not bad, f'heavy deps pulled into NUC: {bad}'; "
        "print('CLEAN')"
    )
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "CLEAN"


# ---------------------------------------------------------------------------
# 3. Full Loopback TCP NUC <-> PC2 RealRobotBackend <-> Clean MCP + Sandbox
# ---------------------------------------------------------------------------


def test_full_loopback_e2e_fr3_and_piper_contracts_and_sandboxed_custom_policy(tmp_path: Path):
    """End-to-end loopback test: FR3 + Piper contracts, observe/execute/read_segment, and sandboxed custom policy."""
    # --- FR3 Server + Client + Backend + MCP ---
    dev_fr3 = FakeFR3Device(has_ft_sensor=True, dual_arm=False)
    eng_fr3 = RealControlEngine(dev_fr3, armed=True)
    srv = NucControlServer(eng_fr3, host="127.0.0.1", port=0, supervision_hz=100.0, state_push_hz=50.0)
    host, port = srv.start()
    client = NucControlClient(host, port)
    cam_calls = [0]

    def fake_cameras(names: Sequence[str] | None) -> dict[str, dict[str, Any]]:
        cam_calls[0] += 1
        K = [[600.0, 0.0, 32.0], [0.0, 600.0, 24.0], [0.0, 0.0, 1.0]]
        rgb = np.full((48, 64, 3), 100, dtype=np.uint8)
        depth = np.full((48, 64), 0.65, dtype=np.float32)
        all_cams = {
            "external": {"rgb": rgb, "depth": depth, "intrinsic": K, "camera_to_world": np.eye(4), "pixel_origin": "center"},
            "wrist": {"rgb": rgb, "depth": depth, "intrinsic": K, "camera_to_world": np.eye(4), "pixel_origin": "center", "mounted_on": "fr3_hand_tcp"},
        }
        if names is None:
            return all_cams
        return {k: all_cams[k] for k in names if k in all_cams}

    try:
        client.connect()
        ws = tmp_path / "fr3_desk"
        backend = RealRobotBackend(
            episode_id="real-fr3-001",
            task_prompt="Insert D-shaped peg into matching slot.",
            workspace_dir=ws,
            nuc_client=client,
            camera_provider=fake_cameras,
            pixel_origin="center",
            camera_frame_target="base",
        )
        mcp = build_real_mcp_server(backend)

        # Prompt & schema hygiene checks (FR3 + Piper)
        fr3_prompt = backend.system_prompt()
        assert 1500 <= len(fr3_prompt) <= 3500
        assert 'read(path="*.png")' in fr3_prompt
        assert "(7-DoF) (7-DoF)" not in fr3_prompt
        assert fr3_prompt.count("`") % 2 == 0, "unbalanced backticks in FR3 prompt"
        fr3_tools = asyncio.run(mcp.list_tools())
        fr3_blob = json.dumps([t.model_dump(by_alias=True, exclude_none=True) for t in fr3_tools], separators=(",", ":"))
        assert len(fr3_blob) <= 7500
        for leak in ("ObstacleWipe", "wiper_tip", "frontview", "sideview", "verifier", ".eta-obs", "episode_id"):
            assert leak.lower() not in fr3_prompt.lower()
            assert leak.lower() not in fr3_blob.lower()
        fr3_map = {t.name: t.input_schema for t in fr3_tools}
        assert fr3_map["execute"]["properties"]["stop_conditions"]["properties"]["max_force_n"]["maximum"] == 35.0
        assert set(fr3_map["set_controller"]["properties"]["mode"]["enum"]) >= {
            "joint_traj", "osc", "cartesian_impedance", "ik_pd", "joint_pd", "hybrid_force", "custom",
        }
        fr3_curobo_schemas = build_real_tool_schemas(backend.capabilities, has_curobo=True)
        assert "duration_s" not in fr3_curobo_schemas["curobo_solve_ik"]["properties"]["target_pose"]["properties"]

        # Piper (non-FT dual-arm) contract checks
        piper_caps = FakeFR3Device(has_ft_sensor=False, dual_arm=True).get_capabilities()
        piper_spec = build_real_robot_spec(piper_caps, cameras={"external": {"wh": [960, 540], "pixel_origin": "corner"}})
        piper_prompt = build_real_robot_system_prompt(piper_spec)
        piper_schemas = build_real_tool_schemas(piper_caps)
        assert 'read(path="*.png")' in piper_prompt
        assert piper_prompt.count("`") % 2 == 0
        assert "max_force_n" not in piper_schemas["execute"]["properties"]["stop_conditions"]["properties"]
        assert "left_pose" not in piper_schemas["execute"]["properties"]["dual_arm"]["properties"]

        # 1. observe() captures + capture_id point_queries does NOT re-capture
        cam_calls[0] = 0
        obs_res = asyncio.run(mcp.call_tool("observe", {"delivery": "images"}))
        assert not obs_res.is_error and cam_calls[0] == 1
        obs_json = json.loads(obs_res.content[0].text)
        cid = obs_json["capture_id"]
        pq_res = asyncio.run(mcp.call_tool("observe", {"capture_id": cid, "point_queries": {"external": [[0.5, 0.5]]}}))
        assert not pq_res.is_error and cam_calls[0] == 1  # Zero extra camera capture!
        assert json.loads(pq_res.content[0].text)["point_queries"]["external"][0] is not None

        # 2. Default execute(q_target=..., include_images=False) -> zero camera captures + readable trace_0001.npz
        ex_res = asyncio.run(mcp.call_tool("execute", {"q_target": [0.0, -0.7, 0.0, -2.3, 0.0, 1.5, 0.7]}))
        assert not ex_res.is_error and cam_calls[0] == 1
        ex_json = json.loads(ex_res.content[0].text)
        assert ex_json["segment"] == 1
        trace1 = sdk.read_segment(1, metadata_path=ws / "obs" / "episode_metadata.json")
        assert "summary_json" in trace1 and "q" in trace1

        # 3. execute(include_images=True) -> exactly 1 capture
        ex2_res = asyncio.run(mcp.call_tool("execute", {"gripper": "close", "include_images": True}))
        assert not ex2_res.is_error and cam_calls[0] == 2
        assert len(ex2_res.content) > 1  # PNG frames attached

        # 4. Off-process sandboxed custom policy (action_space="bounded_reference") with live gain + wrench_ff + stop
        custom_code = (
            "def compute_action(obs, goal):\n"
            "    p = list(obs['ee_pos_m'])\n"
            "    if goal.get('stop_now') or p[0] >= 0.46:\n"
            "        return {'stop': True, 'reason': 'aligned'}\n"
            "    return {\n"
            "        'pos': [p[0] + 0.015, p[1], p[2]],\n"
            "        'quat_wxyz': obs['ee_quat_wxyz'],\n"
            "        'gains': {'kp_pos': [0.0, 900.0, 900.0]},\n"
            "        'wrench_ff': [0.0, 0.0, -3.0, 0.0, 0.0, 0.0],\n"
            "        'stop': False,\n"
            "    }\n"
        )
        sc_res = asyncio.run(
            mcp.call_tool("set_controller", {"mode": "custom", "inner_mode": "cartesian_impedance", "rate_hz": 40.0, "code": custom_code})
        )
        assert not sc_res.is_error, sc_res.content[0].text
        c_exec = asyncio.run(mcp.call_tool("execute", {"custom_goal": {"stop_now": False}, "duration_s": 2.0}))
        assert not c_exec.is_error, c_exec.content[0].text
        c_json = json.loads(c_exec.content[0].text)
        assert c_json["stop_trigger"] == "aligned"
        assert dev_fr3.ee_pos[0] >= 0.46

        # 5. submit() is idempotent and blocks subsequent execute
        sub1 = json.loads(asyncio.run(mcp.call_tool("submit", {"reason": "done"})).content[0].text)
        sub2 = json.loads(asyncio.run(mcp.call_tool("submit", {})).content[0].text)
        assert sub1["status"] == "submitted" and sub2["status"] == "already_submitted"
        post_ex = asyncio.run(mcp.call_tool("execute", {"gripper": "open"}))
        assert post_ex.is_error

        # 6. mcp==2.2.0 MCPServer subclass builds and serves list_tools & call_tool cleanly
        http_mcp = mcp.build_mcp_server()
        assert len(asyncio.run(http_mcp.list_tools())) == 4
        st_res = asyncio.run(http_mcp.call_tool("observe", {"delivery": "state"}))
        assert not st_res.is_error

        backend.close()
    finally:
        client.close()
        srv.close()


def test_astra_gate_regressions_wire_cap_hybrid_continuity_waypoints_and_dual_arm():
    """Targeted regressions for every P0/P1 defect found during Astra 6.3 review gate."""
    from eta_runtime.real.nuc.server import _fit_result_to_wire

    # 1. Oversized 600-sample result fits strictly <= 48 KiB wire budget (never kills supervision!)
    big_samples = [{"t_nuc_ns": i, "q": [0.1] * 7, "ee_pos_m": [0.4, 0.0, 0.3], "ee_jacobian": [[0.0] * 7] * 6} for i in range(600)]
    fitted = _fit_result_to_wire({"segment": 1, "samples": big_samples, "state": big_samples[-1]})
    enc = encode_message({"v": 1, "kind": "evt", "event": "result", "session": "s", "segment": 1, "body": fitted})
    assert len(enc) <= 50000
    assert "ee_jacobian" not in fitted["state"]

    # 2. Hybrid force contact transition resets probe integral (zero 21mm discontinuity jump!)
    t_ns = [1_000_000_000]
    dev = FakeFR3Device()
    dev.ee_pos = np.array([0.45, 0.0, 0.365])
    dev.spring_z_m = 0.340
    dev.spring_k_n_m = 500.0
    eng = RealControlEngine(dev, clock_ns=lambda: t_ns[0], armed=True)
    eng.configure({"mode": "hybrid_force", "force_axis": "-z", "force_target_n": 10.0, "admittance_damping_ns_m": 200.0})
    eng.start_segment(1, {"goal": {}, "duration_s": 5.0})
    # Probe down for 1.0s in free air (0.365 -> 0.345, still above spring_z_m=0.340, s=20mm)
    for _ in range(100):
        t_ns[0] += 10_000_000
        eng.renew_lease(1)
        eng.step_supervision()
    assert eng._active is not None and not eng._active.contact_confirmed
    assert eng._active.admittance_s_m == pytest.approx(0.020, abs=1e-4)
    # Now simulate first contact at z = 0.338 (1 N >= 0.5 N threshold)
    dev.ee_pos = np.array([0.45, 0.0, 0.338])
    z_before = float(dev.ee_pos[2])
    t_ns[0] += 10_000_000
    eng.renew_lease(1)
    eng.step_supervision()
    assert eng._active.contact_confirmed
    assert abs(float(dev.updated_cartesian[-1]["pos"][2]) - z_before) < 0.001, "contact transition jumped!"
    eng.stop_segment(reason="done")

    # 3. joint_pd steps sequentially through intermediate waypoints (never skips wp[0]/wp[1])
    dev2 = FakeFR3Device()
    eng2 = RealControlEngine(dev2, clock_ns=lambda: t_ns[0], armed=True)
    eng2.configure({"mode": "joint_pd"})
    wp0 = [0.1, -0.7, 0.0, -2.3, 0.0, 1.5, 0.7]
    wp1 = [0.2, -0.7, 0.0, -2.3, 0.0, 1.5, 0.7]
    wp2 = [0.3, -0.7, 0.0, -2.3, 0.0, 1.5, 0.7]
    eng2.start_segment(2, {"goal": {"q_waypoints": [wp0, wp1, wp2]}, "duration_s": 5.0})
    t_ns[0] += 10_000_000
    assert eng2.step_supervision() is None
    np.testing.assert_allclose(dev2.updated_joint[-1]["q"], wp0)
    t_ns[0] += 10_000_000
    assert eng2.step_supervision() is None
    np.testing.assert_allclose(dev2.updated_joint[-1]["q"], wp1)
    t_ns[0] += 10_000_000
    assert eng2.step_supervision() is None
    np.testing.assert_allclose(dev2.updated_joint[-1]["q"], wp2)
    t_ns[0] += 10_000_000
    res_wp = eng2.step_supervision()
    assert res_wp is not None and res_wp["stop_trigger"] == "target_reached"

    # 4. custom + hybrid_force runs admittance loop & respects live force_target_n
    dev3 = FakeFR3Device()
    dev3.ee_pos = np.array([0.45, 0.0, 0.335])
    dev3.spring_z_m = 0.340
    eng3 = RealControlEngine(dev3, clock_ns=lambda: t_ns[0], armed=True)
    eng3.configure({"mode": "custom", "inner_mode": "hybrid_force", "force_axis": "-z", "force_target_n": 5.0})
    eng3.start_segment(3, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    t_ns[0] += 10_000_000
    eng3.update_streaming(3, {"action": {"pos": [0.45, 0.0, 0.335], "force_target_n": 12.0}})
    z_pre = float(dev3.ee_pos[2])
    t_ns[0] += 10_000_000
    eng3.step_supervision()
    assert dev3.ee_pos[2] < z_pre  # Actively pushed down toward 12 N target!
    eng3.stop_segment(reason="done")

    # 5. hard_force_guard latches FAULT; clear_fault while RUNNING stops arm first
    dev4 = FakeFR3Device()
    eng4 = RealControlEngine(dev4, clock_ns=lambda: t_ns[0], armed=True)
    eng4.configure({"mode": "osc"})
    eng4.start_segment(4, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}, "duration_s": 5.0})
    dev4.wrench_world = np.array([0.0, 0.0, 40.0, 0.0, 0.0, 0.0])
    t_ns[0] += 10_000_000
    res_hf = eng4.step_supervision()
    assert res_hf is not None and res_hf["stop_trigger"] == "hard_force_guard"
    assert eng4.machine_state == "FAULT"
    eng4.clear_fault(recover_hardware=True)
    eng4.arm()
    eng4.start_segment(5, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}, "duration_s": 5.0})
    stops_before = dev4.stop_calls
    eng4.clear_fault(recover_hardware=False)
    assert dev4.stop_calls == stops_before + 1 and not dev4.is_in_control

    # 6. Dual-arm 12-DoF Piper joint_pd default gains + dual_arm q targets
    dev_p = FakeFR3Device(has_ft_sensor=False, dual_arm=True)
    eng_p = RealControlEngine(dev_p, clock_ns=lambda: t_ns[0], armed=True)
    rep_p = eng_p.configure({"mode": "joint_pd"})
    assert len(rep_p["active_controller"]["kp_joint"]) == 12
    eng_p.start_segment(1, {"goal": {"dual_arm": {"left_q_target": [0.1] * 6, "right_q_target": [0.2] * 6}}, "duration_s": 2.0})
    t_ns[0] += 10_000_000
    assert eng_p.step_supervision() is None
    t_ns[0] += 10_000_000
    res_p = eng_p.step_supervision()
    assert res_p is not None and res_p["stop_trigger"] == "target_reached"
    assert res_p["force_peak_n"] is None
    np.testing.assert_allclose(dev_p.q, [0.1] * 6 + [0.2] * 6)


def test_joint_review_hardening_regressions(tmp_path: Path):
    """Regressions for all P0/P1/P2 safety and contract fixes from joint Antigravity + Codex 6.3 Astra review."""
    import queue as _queue
    from types import SimpleNamespace
    from eta_runtime.real.nuc.fr3 import FR3Config, FR3HardwareAdapter
    from eta_runtime.real.nuc.server import _fit_result_to_wire

    # 1. Wire rejects float overflow 1e999 -> Inf
    with pytest.raises(WireError):
        decode_message(b'{"v":1,"x":1e999}\n')

    # 2. FR3 near-singularity all-zero O_F_ext_hat_K must be flagged wrench_valid=False (never 0.0 N!)
    adapter = FR3HardwareAdapter(FR3Config(gripper_kind="none"))
    J_sing = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 0.03])
    J_sing = np.hstack([J_sing, np.zeros((6, 1))])
    fake_state = SimpleNamespace(
        q=[0.0] * 7,
        dq=[0.0] * 7,
        q_d=[0.0] * 7,
        tau_J=[0.0] * 7,
        tau_ext_hat_filtered=[0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        O_T_EE=SimpleNamespace(matrix=np.eye(4)),
        EE_T_K=SimpleNamespace(matrix=np.eye(4)),
        O_F_ext_hat_K=[0.0] * 6,
        joint_contact=[0] * 7,
        cartesian_contact=[0] * 6,
        joint_collision=[0] * 7,
        cartesian_collision=[0] * 6,
        robot_mode="Move",
    )
    adapter._f = SimpleNamespace(Frame=SimpleNamespace(EndEffector="ee"))
    adapter._robot = SimpleNamespace(
        state=fake_state,
        is_in_control=True,
        model=SimpleNamespace(zero_jacobian=lambda _frame, _s: J_sing),
    )
    st_sing = adapter.read_state()
    assert st_sing["wrench_valid"] is False
    assert st_sing["wrench_world_n_nm"] is None
    assert st_sing["force_norm_n"] is None

    # 3. Switching custom inner_mode resets gains (never leaks cartesian_impedance kp=2200 into osc max=600!)
    t_ns = [1_000_000_000]
    dev = FakeFR3Device()
    eng = RealControlEngine(dev, clock_ns=lambda: t_ns[0], armed=True)
    eng.configure({"mode": "custom", "inner_mode": "cartesian_impedance", "kp_pos": [2200.0, 2200.0, 2200.0]})
    rep_osc = eng.configure({"mode": "custom", "inner_mode": "osc"})
    assert max(rep_osc["active_controller"]["kp_pos"]) <= 600.0

    # 4. Velocity limit enforced on ee_poses + measured TCP workspace_guard + FK workspace check on q_target
    eng.configure({"mode": "cartesian_impedance"})
    rep_vel = eng.start_segment(
        1,
        {"goal": {"ee_poses": [{"pos": [0.65, 0.0, 0.35], "duration_s": 0.05}]}, "duration_s": 0.5},
    )
    assert "velocity_clamped" in rep_vel["clamped_fields"]
    assert eng._active is not None and eng._active.pose_waypoints[0][2] >= (0.20 / 0.30) - 1e-6
    # Measured TCP leaving workspace (>2 cm outside) triggers workspace_guard
    dev.ee_pos = np.array([0.90, 0.0, 0.35])
    t_ns[0] += 10_000_000
    res_ws = eng.step_supervision()
    assert res_ws is not None and res_ws["stop_trigger"] == "workspace_guard"
    dev.ee_pos = np.array([0.45, 0.0, 0.35])

    # FK workspace rejection on q_target when device exposes solve_fk_and_jacobian
    dev.solve_fk_and_jacobian = lambda _q: (np.array([1.5, 0.0, 0.35]), np.eye(3), np.zeros((6, 7)))  # type: ignore[attr-defined]
    eng.configure({"mode": "joint_traj"})
    with pytest.raises(EngineError, match="outside workspace"):
        eng.start_segment(2, {"goal": {"q_target": list(FR3_Q_HOME_RAD)}})
    delattr(dev, "solve_fk_and_jacobian")

    # 5. Premature joint_traj exit without reaching target -> motion_aborted and NO post-motion gripper close!
    dev.auto_finish_joint_traj_after = 1
    dev.gripper_width = 0.085
    eng.configure({"mode": "joint_traj"})
    eng.start_segment(3, {"goal": {"q_target": [0.5, -0.7, 0.0, -2.3, 0.0, 1.5, 0.7], "gripper": 0.0}, "duration_s": 2.0})
    dev.q = np.array(FR3_Q_HOME_RAD, dtype=np.float64)  # Simulate early stop far from goal
    t_ns[0] += 10_000_000
    res_abort = eng.step_supervision()
    assert res_abort is not None and res_abort["stop_trigger"] == "motion_aborted"
    assert res_abort["gripper_result"] is None and dev.gripper_width == pytest.approx(0.085)
    dev.auto_finish_joint_traj_after = 2

    # 6. Hybrid force: no tick-1 jump to far ee_poses waypoint + contact_lost stops instead of pushing into air
    dev.ee_pos = np.array([0.45, 0.0, 0.35])
    dev.wrench_world = np.zeros(6)
    dev.spring_z_m = None
    eng.configure({"mode": "hybrid_force", "force_axis": "-z", "force_target_n": 10.0})
    eng.start_segment(4, {"goal": {"ee_poses": [{"pos": [0.45, 0.0, 0.25]}]}, "duration_s": 5.0})
    t_ns[0] += 5_000_000
    assert eng.step_supervision() is None
    assert abs(float(dev.updated_cartesian[-1]["pos"][2]) - 0.35) < 0.002, "hybrid_force jumped on tick 1!"
    # Establish contact, then drop contact for >= 150 ms -> must stop cleanly with contact_lost
    dev.wrench_world = np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0])
    t_ns[0] += 10_000_000
    assert eng.step_supervision() is None
    assert eng._active is not None and eng._active.contact_confirmed
    dev.wrench_world = np.zeros(6)
    res_lost = None
    for _ in range(20):
        t_ns[0] += 10_000_000
        eng.renew_lease(4)
        res_lost = eng.step_supervision()
        if res_lost is not None:
            break
    assert res_lost is not None and res_lost["stop_trigger"] == "contact_lost"

    # 7. Deadman strictness: custom rejects renew_lease, empty action, and wrench_ff on hybrid_force
    eng.configure({"mode": "custom", "inner_mode": "hybrid_force", "force_axis": "-z", "force_target_n": 6.0})
    eng.start_segment(5, {"goal": {"custom_goal": {}}, "duration_s": 3.0})
    with pytest.raises(EngineError, match="update_streaming"):
        eng.renew_lease(5)
    with pytest.raises(EngineError, match="non-empty"):
        eng.update_streaming(5, {"action": {}})
    with pytest.raises(EngineError, match="wrench_ff"):
        eng.update_streaming(5, {"action": {"wrench_ff": [0.0, 0.0, -5.0, 0.0, 0.0, 0.0]}})
    eng.stop_segment(reason="done")

    # 8. Peak-force sample pinned under decimation + saturated send_queue never drops result + auth_token handshake
    samples_600 = [
        {"t_nuc_ns": i, "q": [0.1] * 7, "ee_pos_m": [0.4, 0.0, 0.3], "force_norm_n": 27.5 if i == 317 else 0.5}
        for i in range(600)
    ]
    fitted = _fit_result_to_wire({"segment": 1, "samples": samples_600, "state": samples_600[-1]})
    assert any(abs(float(s["force_norm_n"]) - 27.5) < 1e-6 for s in fitted["samples"])

    dev_s = FakeFR3Device()
    eng_s = RealControlEngine(dev_s, armed=True)
    srv = NucControlServer(eng_s, host="127.0.0.1", port=0, auth_token="top-secret")
    host, port = srv.start()
    try:
        # Saturated send_queue evicts oldest state push instead of dropping result frame
        q_full: _queue.Queue[bytes] = _queue.Queue(maxsize=2)
        q_full.put_nowait(b"state1\n")
        q_full.put_nowait(b"state2\n")
        srv._send_queue = q_full
        srv._emit_result_event({"segment": 9, "stop_trigger": "target_reached", "samples": []})
        drained = [q_full.get_nowait(), q_full.get_nowait()]
        assert any(b'"event":"result"' in f for f in drained)
        srv._send_queue = None

        # Wrong token rejected; correct token connects
        bad_cli = NucControlClient(host, port, auth_token="wrong")
        with pytest.raises(Exception, match="authentication failed"):
            bad_cli.connect()
        bad_cli.close()

        cli = NucControlClient(host, port, auth_token="top-secret")
        cli.connect()
        try:
            # 9. MCP schema validation rejects unknown fields; submit() blocks queued execute; stale wrist rejected
            def stale_cam(_names: Sequence[str] | None) -> dict[str, dict[str, Any]]:
                return {
                    "wrist": {
                        "rgb": np.zeros((16, 16, 3), dtype=np.uint8),
                        "depth": np.full((16, 16), 0.5, dtype=np.float32),
                        "intrinsic": [[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]],
                        "camera_to_world": np.eye(4),
                        "pixel_origin": "center",
                        "ee_shift_during_capture_m": 0.025,
                        "wrist_pose_stale": True,
                    }
                }

            backend = RealRobotBackend(
                episode_id="hardening-01",
                task_prompt="test",
                workspace_dir=tmp_path / "ws_hardening",
                nuc_client=cli,
                camera_provider=stale_cam,
            )
            mcp = build_real_mcp_server(backend)
            bad_obs = asyncio.run(mcp.call_tool("observe", {"unknown_arg": 123}))
            assert bad_obs.is_error and "unknown field" in bad_obs.content[0].text

            obs_ok = asyncio.run(mcp.call_tool("observe", {"delivery": "files"}))
            assert not obs_ok.is_error
            cid = json.loads(obs_ok.content[0].text)["capture_id"]
            pq_stale = asyncio.run(mcp.call_tool("observe", {"capture_id": cid, "point_queries": {"wrist": [[0.5, 0.5]]}}))
            assert pq_stale.is_error and "moved >5 mm" in pq_stale.content[0].text

            # Submit vs queued execute race: queued execute must fail and NOT close gripper
            async def _race_submit_and_execute() -> tuple[Any, Any]:
                await backend.set_controller({"mode": "cartesian_impedance"})
                t_exec1 = asyncio.create_task(
                    backend.execute({"ee_poses": [{"pos": [0.55, 0.0, 0.35], "duration_s": 2.0}], "duration_s": 4.0})
                )
                await asyncio.sleep(0.05)
                t_exec2 = asyncio.create_task(backend.execute({"gripper": 0.0}))
                await asyncio.sleep(0.02)
                sub_res, _ = await backend.submit(reason="preempt_test")
                r1 = await t_exec1
                r2_err = None
                try:
                    await t_exec2
                except RuntimeError as exc:
                    r2_err = str(exc)
                return sub_res, r2_err

            dev_s.gripper_width = 0.085
            sub_res, r2_err = asyncio.run(_race_submit_and_execute())
            assert sub_res["status"] == "submitted"
            assert r2_err is not None and "already submitted" in r2_err
            assert dev_s.gripper_width == pytest.approx(0.085)
            backend.close()
        finally:
            cli.close()
    finally:
        srv.close()
