"""Comprehensive offline unit & loopback E2E tests for Real-Robot Control & unified robot_sdk."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

import eta_runtime.control_v1 as sdk
from eta_runtime.control_v1 import control_math
from eta_runtime.control_v1.sandbox import CustomAction, CustomControllerError, SandboxedTorquePolicy
from eta_runtime.control_v1.vision import Frame, load_capture, project_check, triangulate
from eta_runtime.real.nuc.engine import EngineError, RealControlEngine
from eta_runtime.real.nuc.fr3 import FR3_DEFAULT_LIMITS, FR3_JOINT_LIMITS_RAD, FR3_JOINT_NAMES, FR3_Q_HOME_RAD, ROBOTIQ_2F85_DEFAULT_GEOMETRY
from eta_runtime.real.nuc.fr3 import FR3HardwareAdapter, Robotiq2F85Adapter
from eta_runtime.real.nuc.server import NucControlServer
from eta_runtime.real.pc2.backend import RealRobotBackend
from eta_runtime.real.pc2.client import NucClientError, NucControlClient
from eta_runtime.real.pc2.contracts import build_real_robot_spec, build_real_robot_system_prompt, build_real_v3_tool_schemas
from eta_runtime.real.pc2.mcp_server import build_real_control_v1_server
from eta_runtime.real.wire import WireError, decode_message, encode_message, make_event, make_reply, make_request


@pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="requires the sim extra")
def test_real_mujoco_demo():
    script = Path(__file__).resolve().parents[1] / "scripts" / "demo_real_sim.py"
    result = subprocess.run([sys.executable, str(script), "--smoke-test"],
                            check=True, capture_output=True, text=True, timeout=10)
    joint, cartesian, hybrid = json.loads(result.stdout)
    assert [row["mode"] for row in (joint, cartesian, hybrid)] == [
        "joint_traj", "cartesian_impedance", "hybrid_force",
    ]
    assert all(row["samples"] > 1 for row in (joint, cartesian, hybrid))
    assert joint["stop"] == cartesian["stop"] == "target_reached"
    assert joint["joint_motion_rad"] > 0.02
    assert cartesian["tcp_motion_m"] > 0.005
    assert hybrid["stop"] == "segment_timeout"
    assert hybrid["force_peak_n"] > 0.5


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
    t_ns[0] += 5_000_000  # 5 ms -> osc rate_per_s=2000 -> max step = 10.0
    eng.update_streaming(3, {"action": {"pos": [0.45, 0.0, 0.35], "gains": {"kp_pos": [500.0, 100.0, 100.0]}}})
    assert dev.updated_cartesian[-1]["kp_pos"][0] == pytest.approx(110.0, abs=1e-6)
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
        mcp = build_real_control_v1_server(backend)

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
        fr3_curobo_schemas = build_real_v3_tool_schemas(backend.capabilities, has_curobo=True)
        assert "duration_s" not in fr3_curobo_schemas["curobo_solve_ik"]["properties"]["target_pose"]["properties"]

        # Piper (non-FT dual-arm) contract checks
        piper_caps = FakeFR3Device(has_ft_sensor=False, dual_arm=True).get_capabilities()
        piper_spec = build_real_robot_spec(piper_caps, cameras={"external": {"wh": [960, 540], "pixel_origin": "corner"}})
        piper_prompt = build_real_robot_system_prompt(piper_spec)
        piper_schemas = build_real_v3_tool_schemas(piper_caps)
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


def test_regressions_wire_cap_hybrid_continuity_waypoints_and_dual_arm():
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


def test_collision_peak_deadline_wire_and_custom_obs(tmp_path: Path):

    # 1. hardware_collision & hardware_reflex record the triggering tick's force_peak_n (and null on invalid wrench)
    t_ns = [1_000_000_000]

    class _CollidingFR3(FakeFR3Device):
        def __init__(self) -> None:
            super().__init__()
            self.colliding = False

        def read_state(self) -> dict[str, Any]:
            st = super().read_state()
            if self.colliding:
                st["contact_flags"]["cartesian_collision"] = [True] * 6
            return st

    dev_c = _CollidingFR3()
    eng_c = RealControlEngine(dev_c, clock_ns=lambda: t_ns[0], armed=True)
    eng_c.configure({"mode": "osc"})
    eng_c.start_segment(1, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}, "duration_s": 5.0})
    t_ns[0] += 10_000_000
    assert eng_c.step_supervision() is None
    dev_c.wrench_world = np.array([43.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    dev_c.colliding = True
    t_ns[0] += 10_000_000
    res_c = eng_c.step_supervision()
    assert res_c is not None and res_c["stop_trigger"] == "hardware_collision"
    assert res_c["force_peak_n"] == pytest.approx(43.0)
    assert res_c["force_valid_samples"] == 2

    # Invalid wrench on reflex tick -> honest None
    dev_r = FakeFR3Device()
    eng_r = RealControlEngine(dev_r, clock_ns=lambda: t_ns[0], armed=True)
    eng_r.configure({"mode": "osc"})
    eng_r.start_segment(1, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}, "duration_s": 5.0})
    dev_r.wrench_valid = False
    dev_r.in_reflex = True
    t_ns[0] += 10_000_000
    res_r = eng_r.step_supervision()
    assert res_r is not None and res_r["stop_trigger"] == "hardware_reflex"
    assert res_r["force_peak_n"] is None

    # 2. Segment deadline race on update_streaming & renew_lease classifies as segment_timeout (genuine deadman stays deadman_timeout)
    for op_kind in ("update", "renew", "deadman"):
        dev_d = FakeFR3Device()
        t_d = [0]
        eng_d = RealControlEngine(dev_d, clock_ns=lambda _t=t_d: _t[0], armed=True)
        if op_kind == "renew":
            eng_d.configure({"mode": "osc"})
            eng_d.start_segment(1, {"goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35]}]}, "duration_s": 1.0})
        else:
            eng_d.configure({"mode": "custom", "inner_mode": "cartesian_impedance"})
            eng_d.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 1.0})
        if op_kind == "deadman":
            # Skip renewals -> lease expires at 200ms < 1000ms deadline
            t_d[0] = 250_000_000
            with pytest.raises(EngineError, match="deadman_timeout"):
                eng_d.update_streaming(1, {"action": {"pos": [0.45, 0.0, 0.35]}})
            (pending,) = eng_d.pop_pending_results()
            assert pending["stop_trigger"] == "deadman_timeout"
        else:
            # Healthy renewals push lease_deadline_ns == deadline_ns at t=900ms, then op fires at t=1000ms
            t_d[0] = 150_000_000
            for step_ms in (150, 300, 450, 600, 750, 900):
                t_d[0] = step_ms * 1_000_000
                sid = eng_d.sample_state()["sample_id"]
                if op_kind == "update":
                    eng_d.update_streaming(1, {"sample_id": sid, "action": {"pos": [0.45, 0.0, 0.35]}})
                else:
                    eng_d.renew_lease(1, sample_id=sid)
            t_d[0] = 1_000_000_000
            with pytest.raises(EngineError, match="segment_timeout"):
                if op_kind == "update":
                    eng_d.update_streaming(1, {"action": {"pos": [0.45, 0.0, 0.35]}})
                else:
                    eng_d.renew_lease(1)
            (pending,) = eng_d.pop_pending_results()
            assert pending["stop_trigger"] == "segment_timeout"

    # 3. _fit_result_to_wire pins first, peak-force, and last samples AND op=="update" compacts inline custom stop result
    dev_w = FakeFR3Device()
    t_w = [0]
    eng_w = RealControlEngine(dev_w, clock_ns=lambda: t_w[0], armed=True)
    srv_w = NucControlServer(eng_w, host="127.0.0.1", port=0)
    eng_w.configure({"mode": "custom", "inner_mode": "cartesian_impedance"})
    eng_w.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 10.0})
    for i in range(250):
        t_w[0] = (i + 1) * 10_000_000
        dev_w.wrench_world[0] = 5.35 if i == 137 else 0.0
        if i % 5 == 0:
            sid = eng_w.sample_state()["sample_id"]
            eng_w.update_streaming(1, {"sample_id": sid, "action": {"pos": [0.45, 0.0, 0.35]}})
        assert eng_w.step_supervision() is None
    # Trigger inline stop=True through server._dispatch_line -> must stay strictly under 64 KiB & retain 5.35 N peak!
    srv_w._active_session = "sess1234"
    srv_w._last_seq = 0
    raw_req = encode_message(make_request(op="update", session="sess1234", seq=1, segment=1, body={"action": {"stop": True, "reason": "seated"}}))
    rep_msg = srv_w._dispatch_line(raw_req)
    assert rep_msg["ok"] is True
    enc_rep = encode_message(rep_msg)
    assert len(enc_rep) <= 65536
    fit_samples = rep_msg["body"]["result"]["samples"]
    assert fit_samples[0]["t_nuc_ns"] == 10_000_000
    assert max(float(s["force_norm_n"]) for s in fit_samples) == pytest.approx(5.35)
    assert [s["t_nuc_ns"] for s in fit_samples] == sorted({s["t_nuc_ns"] for s in fit_samples})

    # 4. Live loopback custom policy receives elapsed_s & 0-based step (fresh after disposable dry-run) + dual NPZ keys
    dev_e2e = FakeFR3Device()
    eng_e2e = RealControlEngine(dev_e2e, armed=True)
    srv_e2e = NucControlServer(eng_e2e, host="127.0.0.1", port=0, supervision_hz=100.0, state_push_hz=50.0)
    host, port = srv_e2e.start()
    client = NucControlClient(host, port)
    client.connect()
    try:
        backend = RealRobotBackend(
            episode_id="playtest_reg",
            task_prompt="Verify custom obs elapsed_s/step and trace dual keys",
            workspace_dir=tmp_path / "desk",
            nuc_client=client,
            python_bin=sys.executable,
        )
        # Verify prompt/schema contract polish
        prompt = backend.system_prompt()
        assert 'sdk.project_check({"p": xyz}, save_path="work/check.png")' in prompt
        assert "sdk.project_check(...)" not in prompt
        schemas = backend.tool_schemas()
        code_desc = schemas["set_controller"]["properties"]["code"]["description"]
        assert "elapsed_s" in code_desc and "goal={}" in code_desc and '"stop": True' in code_desc
        assert len(json.dumps(schemas)) < 7500

        # Stateful custom policy verifies dry-run did NOT pollute execution count, elapsed_s >= 0, step starts at 0
        code = (
            "COUNT = 0\n"
            "def compute_action(obs, goal):\n"
            "    global COUNT\n"
            "    assert 'elapsed_s' in obs and obs['elapsed_s'] >= 0.0\n"
            "    assert obs['step'] == COUNT, f\"{obs['step']} != {COUNT}\"\n"
            "    COUNT += 1\n"
            "    if COUNT >= 3 and goal.get('finish'):\n"
            "        return {'stop': True, 'reason': 'ok_3_steps'}\n"
            "    return {'pos': obs['ee_pos_m']}\n"
        )
        asyncio.run(backend.set_controller({"mode": "custom", "inner_mode": "cartesian_impedance", "code": code, "rate_hz": 30.0}))
        # Also test invalid first sample followed by valid force sample in trace writing
        backend._write_segment_trace(
            99,
            {
                "segment": 99,
                "samples": [
                    {"t_nuc_ns": 1, "q": [0.0] * 7, "dq": [0.0] * 7, "ee_pos_m": [0.4, 0.0, 0.3], "ee_quat_wxyz": [1.0, 0.0, 0.0, 0.0], "force_norm_n": None},
                    {"t_nuc_ns": 2, "q": [0.0] * 7, "dq": [0.0] * 7, "ee_pos_m": [0.4, 0.0, 0.3], "ee_quat_wxyz": [1.0, 0.0, 0.0, 0.0], "force_norm_n": 6.5},
                ],
            },
        )
        with np.load(tmp_path / "desk" / "traces" / "trace_0099.npz", allow_pickle=False) as z:
            for k in ("ee_pos", "ee_pos_m", "ee_quat", "ee_quat_wxyz", "force", "force_norm_n"):
                assert k in z.files
            assert np.isnan(z["force_norm_n"][0]) and z["force_norm_n"][1] == pytest.approx(6.5)

        res_exec, _ = asyncio.run(backend.execute({"custom_goal": {"finish": True}, "duration_s": 3.0}))
        assert res_exec["stop_trigger"] == "ok_3_steps"
        backend.close()
    finally:
        client.close()
        srv_e2e.close()


def test_osc_settled_early_stop_and_custom_return_schema() -> None:
    """OSC/cartesian_impedance stops early with 'settled' (skipping post-move gripper) when stiction stalls
    outside pos_tol after the final waypoint, while slow 1 mm/s approaches & wrench_ff pushes keep running."""
    # 1. Verify single-arm & dual-arm custom schema return keys match inner_mode accurately & stay < 7.5K
    s1 = build_real_v3_tool_schemas(FakeFR3Device().get_capabilities())
    desc1 = s1["set_controller"]["properties"]["code"]["description"]
    assert "pos/quat_wxyz" in desc1 and "q_target" in desc1 and "force_target_n" in desc1 and len(json.dumps(s1)) < 7500
    assert "joint_pd: q_target; ik_pd: q_target or pos/quat_wxyz" in desc1
    s2 = build_real_v3_tool_schemas(FakeFR3Device(has_ft_sensor=False, dual_arm=True).get_capabilities())
    desc2 = s2["set_controller"]["properties"]["code"]["description"]
    assert "q_left/q_right" in desc2 and "left_pos" not in desc2 and "wrench_ff" not in desc2 and len(json.dumps(s2)) < 7500

    # 2. Stiction stall 8 mm short of target (outside 5 mm pos_tol) -> stops early as 'settled', no gripper fire
    now = [1_000_000_000]
    dev = FakeFR3Device()
    orig_upd = dev.update_cartesian_target

    def _stiction_upd(pos_world, quat_wxyz, **kwargs):
        orig_upd(pos_world, quat_wxyz, **kwargs)
        dev.ee_pos[0] = 0.492  # Fixed obstruction, even when integral trim advances the command.

    dev.update_cartesian_target = _stiction_upd  # type: ignore[method-assign]
    eng = RealControlEngine(dev, armed=True, clock_ns=lambda: now[0])
    eng.configure({"mode": "osc"})
    sid = eng.sample_state()["sample_id"]
    eng.start_segment(
        1,
        {
            "sample_id": sid,
            "goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35], "duration_s": 1.0}], "gripper": 0.0},
            "duration_s": 12.0,
        },
    )
    res = None
    for _ in range(30):  # up to 3.0 s simulated (far shorter than 12.0 s timeout!)
        now[0] += 100_000_000
        eng.renew_lease(1)
        res = eng.step_supervision()
        if res is not None:
            break
    assert res is not None
    assert res["stop_trigger"] == "settled"
    assert res["gripper_result"] is None  # safety: never fire gripper when stalled outside pos_tol!
    assert 1_800_000_000 <= (now[0] - 1_000_000_000) <= 2_100_000_000  # ~1.0s ramp + 0.8s settle window

    # 3. Deliberate wrench_ff push must NOT trigger auto-settled prematurely
    t2_start = now[0]
    sid2 = eng.sample_state()["sample_id"]
    eng.start_segment(
        2,
        {
            "sample_id": sid2,
            "goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35], "duration_s": 0.5}]},
            "overrides": {"wrench_ff": [0.0, 0.0, -5.0, 0.0, 0.0, 0.0]},
            "duration_s": 3.0,
        },
    )
    res2 = None
    for _ in range(20):  # 2.0 s (> 0.5 s + 0.8 s settle window, < 3.0 s duration)
        now[0] += 100_000_000
        eng.renew_lease(2)
        res2 = eng.step_supervision()
        if res2 is not None:
            break
    assert res2 is None and (now[0] - t2_start) == 2_000_000_000
    eng.stop_segment(reason="requested_stop")

    # 4. Slow 1 mm/s compliant approach with tiny dq=0.002 must NOT falsely fire 'settled' — reaches target_reached!
    dev.update_cartesian_target = lambda *a, **kw: None  # type: ignore[method-assign]
    dev.ee_pos = np.array([0.493, 0.0, 0.35], dtype=np.float64)
    dev.dq = np.array([0.002] + [0.0] * 6, dtype=np.float64)
    sid3 = eng.sample_state()["sample_id"]
    eng.start_segment(
        3,
        {
            "sample_id": sid3,
            "goal": {"ee_poses": [{"pos": [0.50, 0.0, 0.35], "duration_s": 0.5}]},
            "duration_s": 6.0,
            "stop_conditions": {"pos_tol_m": 0.005},
        },
    )
    res3 = None
    for i in range(40):  # 4.0 s -> moves 3.5 mm after t=0.5s (0.493 -> 0.4965, inside 5 mm tol!)
        now[0] += 100_000_000
        eng.renew_lease(3)
        if i >= 5:
            dev.ee_pos[0] += 0.0001  # 1 mm/s slow approach!
        res3 = eng.step_supervision()
        if res3 is not None:
            break
    assert res3 is not None
    assert res3["stop_trigger"] == "target_reached"


def test_hardware_motion_guards(tmp_path: Path) -> None:
    # 1. hybrid_force anchors pre-contact probe at measured TCP (no 200mm plunge!) and stops on contact_lost
    now = [1_000_000_000]
    dev_hf = FakeFR3Device()
    dev_hf.ee_pos = np.array([0.45, 0.0, 0.35], dtype=np.float64)
    cmds_hf: list[np.ndarray] = []
    orig_hf_upd = dev_hf.update_cartesian_target

    def _rec_hf(pos_world, quat_wxyz, **kwargs):
        cmds_hf.append(np.asarray(pos_world, dtype=np.float64).copy())
        orig_hf_upd(pos_world, quat_wxyz, **kwargs)

    dev_hf.update_cartesian_target = _rec_hf  # type: ignore[method-assign]
    eng_hf = RealControlEngine(dev_hf, clock_ns=lambda: now[0], armed=True)
    eng_hf.configure({"mode": "hybrid_force", "force_axis": "-z", "force_target_n": 5.0})
    # Waypoint is 200 mm lower in Z: normal probe MUST start at measured z=0.35, NOT jump to z=0.15!
    eng_hf.start_segment(1, {"goal": {"ee_poses": [{"pos": [0.45, 0.0, 0.15], "duration_s": 1.0}]}, "duration_s": 5.0})
    now[0] += 5_000_000
    assert eng_hf.step_supervision() is None
    assert abs(float(cmds_hf[0][2]) - 0.35) < 0.002  # bounded ~0.1 mm probe step, zero 200 mm plunge!
    # Simulate contact confirmed, then sudden contact loss:
    # default behavior re-probes smoothly without killing the segment (zeroes ff_vec, logs contact_lost_reprobe)
    dev_hf.wrench_world = np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0])  # env pushing +z => f_push(-z) = +4N
    now[0] += 10_000_000
    assert eng_hf.step_supervision() is None
    dev_hf.wrench_world = np.zeros(6)  # contact disappears!
    for _ in range(25):
        now[0] += 15_000_000
        eng_hf.renew_lease(1)
        assert eng_hf.step_supervision() is None
    res_reprobe = eng_hf.stop_segment(reason="requested_stop")
    assert "contact_lost_reprobe" in res_reprobe["guard_events"]
    # Opt-in stop_on_contact_lost=True stops cleanly with 'contact_lost' after >=250 ms!
    eng_hf.start_segment(
        2,
        {
            "goal": {"ee_poses": [{"pos": [0.45, 0.0, 0.15], "duration_s": 1.0}]},
            "duration_s": 5.0,
            "stop_conditions": {"stop_on_contact_lost": True},
        },
    )
    dev_hf.wrench_world = np.array([0.0, 0.0, 4.0, 0.0, 0.0, 0.0])
    now[0] += 10_000_000
    assert eng_hf.step_supervision() is None
    dev_hf.wrench_world = np.zeros(6)
    res_lost = None
    for _ in range(25):
        now[0] += 15_000_000
        eng_hf.renew_lease(2)
        res_lost = eng_hf.step_supervision()
        if res_lost is not None:
            break
    assert res_lost is not None and res_lost["stop_trigger"] == "contact_lost"

    # 2. Blocking streaming gripper call runs asynchronously, NEVER blocks supervision/deadman,
    #    AND queued stale streaming gripper commands are cancelled/quiesced on stop_segment()!
    dev_g = FakeFR3Device()
    grip_started = threading.Event()
    grip_release = threading.Event()
    grip_seen: list[float] = []

    def _slow_grip(w: float) -> dict[str, Any]:
        grip_seen.append(float(w))
        if len(grip_seen) == 1:
            grip_started.set()
            grip_release.wait(timeout=2.0)
        return {"gripper_width_m": w}

    dev_g.set_gripper = _slow_grip  # type: ignore[method-assign]
    eng_g = RealControlEngine(dev_g, armed=True)
    eng_g.configure({"mode": "custom", "inner_mode": "cartesian_impedance"})
    eng_g.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    t0 = time.monotonic()
    eng_g.update_streaming(1, {"action": {"pos": [0.45, 0.0, 0.35], "gripper": 0.02}})
    assert (time.monotonic() - t0) < 0.08  # returned immediately without blocking on 2s serial I/O!
    assert grip_started.wait(timeout=0.5)
    # Queue a second streaming gripper open while the first is in flight, then stop segment!
    eng_g.update_streaming(1, {"action": {"pos": [0.45, 0.0, 0.35], "gripper": 0.085}})
    threading.Timer(0.05, grip_release.set).start()
    eng_g.stop_segment(reason="requested_stop")
    # Subsequent synchronous close MUST NOT be overwritten by stale queued 0.085 from dead segment 1!
    eng_g.start_segment(2, {"goal": {"gripper": 0.0}})
    assert grip_seen == [0.02, 0.0], f"stale streaming gripper command leaked across segments: {grip_seen}"

    # 3. Custom mode rejects plain renew_lease AND fresh PC2 backend without loaded policy rejects execute()
    eng_c = RealControlEngine(FakeFR3Device(), armed=True)
    eng_c.configure({"mode": "custom", "inner_mode": "cartesian_impedance"})
    eng_c.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 2.0})
    with pytest.raises(EngineError, match="streaming policy updates"):
        eng_c.renew_lease(1)
    eng_c.stop_segment(reason="requested_stop")

    srv_re = NucControlServer(eng_c, host="127.0.0.1", port=0)
    h_re, p_re = srv_re.start()
    cli_re = NucControlClient(h_re, p_re)
    cli_re.connect()
    try:
        # Also verify allow_remote_arm=False blocks remote arm/clear_fault!
        with pytest.raises(NucClientError, match="remote arm disabled"):
            cli_re.arm()
        be_fresh = RealRobotBackend(
            episode_id="reconnect_guard",
            task_prompt="reconnect",
            workspace_dir=tmp_path / "re_desk",
            nuc_client=cli_re,
            python_bin=sys.executable,
        )
        with pytest.raises(RuntimeError, match="no custom policy is loaded"):
            asyncio.run(be_fresh.execute({"custom_goal": {}, "duration_s": 1.0}))
        be_fresh.close()
    finally:
        cli_re.close()
        srv_re.close()

    # 4. OSC waypoint velocity clamped to max_vel_mps AND switching custom inner_mode resets inherited gains!
    eng_v = RealControlEngine(FakeFR3Device(), armed=True)
    eng_v.configure({"mode": "custom", "inner_mode": "cartesian_impedance", "kp_pos": [2500.0, 2500.0, 2500.0]})
    rep_sw = eng_v.configure({"mode": "custom", "inner_mode": "osc"})
    assert rep_sw["active_controller"]["kp_pos"] == [500.0, 500.0, 500.0]  # reset to osc default [500]*3, never leaked 2500!
    assert rep_sw["active_controller"]["kp_ori"] == [300.0, 300.0, 300.0]
    eng_v.configure({"mode": "osc"})
    rep_vel = eng_v.start_segment(1, {"goal": {"ee_poses": [{"pos": [0.75, 0.0, 0.35], "duration_s": 0.05}]}, "duration_s": 5.0})
    assert "waypoint_vel" in rep_vel["clamped_fields"]
    assert eng_v._active is not None and eng_v._active.pose_waypoints[0][2] >= 0.24  # 0.30m / 1.20m/s >= 0.25s!
    eng_v.stop_segment(reason="requested_stop")

    # 5. joint_traj dropping is_in_control with large residual error -> motion_aborted (NEVER target_reached/gripper!)
    dev_jt = FakeFR3Device()
    eng_jt = RealControlEngine(dev_jt, armed=True)
    eng_jt.start_segment(1, {"goal": {"q_target": [0.5, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0], "gripper": 0.0}, "duration_s": 5.0})
    dev_jt.q = np.array(FR3_Q_HOME_RAD, dtype=np.float64)  # far from target (>0.5 rad error!)
    dev_jt.is_in_control = False
    res_jt = eng_jt.step_supervision()
    assert res_jt is not None and res_jt["stop_trigger"] == "motion_aborted"
    assert res_jt["gripper_result"] is None

    # 7. Legacy compute_torque & bare-vector returns REJECTED on bounded_reference (never become q_target radians!)
    for bad_code in (
        "def compute_torque(obs, goal):\n    return [10.0]*7\n",
        "def compute_action(obs, goal):\n    return [10.0]*7\n",
    ):
        pol = None
        try:
            with pytest.raises(CustomControllerError):
                pol = SandboxedTorquePolicy(bad_code, action_space="bounded_reference", dof=7)
                pol.evaluate_action({"q": [0.0] * 7, "elapsed_s": 0.0, "step": 0}, {})
        finally:
            if pol is not None:
                pol.close()

    # 8. Dual-arm streaming gripper_left/right AND combined arm+gripper post-move both execute cleanly
    dev_dual = FakeFR3Device(has_ft_sensor=False, dual_arm=True)
    dual_g_calls: list[tuple[str, float]] = []
    dual_done = threading.Event()

    def _dual_grip(side: str, w: float) -> dict[str, Any]:
        dual_g_calls.append((side, w))
        if len(dual_g_calls) >= 2:
            dual_done.set()
        return {"side": side, "width_m": w}

    dev_dual.set_dual_gripper = _dual_grip  # type: ignore[attr-defined]
    eng_dual = RealControlEngine(dev_dual, armed=True)
    eng_dual.configure({"mode": "custom", "inner_mode": "joint_pd"})
    eng_dual.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    eng_dual.update_streaming(1, {"action": {"q_left": [0.0] * 6, "gripper_left": 0.01, "gripper_right": 0.04}})
    assert dual_done.wait(timeout=1.0)
    assert ("left", 0.01) in dual_g_calls and ("right", 0.04) in dual_g_calls
    eng_dual.stop_segment(reason="requested_stop")
    # Combined arm + dual-arm gripper post-move
    dual_g_calls.clear()
    eng_dual.configure({"mode": "joint_pd"})
    dev_dual.q = np.zeros(12, dtype=np.float64)
    eng_dual.start_segment(
        2,
        {"goal": {"dual_arm": {"left_q_target": [0.0] * 6, "gripper_left": 0.02, "gripper_right": 0.03}}, "duration_s": 2.0},
    )
    res_dg = eng_dual.step_supervision()
    assert res_dg is not None and res_dg["stop_trigger"] == "target_reached"
    assert isinstance(res_dg["gripper_result"], dict) and set(res_dg["gripper_result"]) == {"left", "right"}


def test_schema_validation_auto_promote_sdk_and_dual_arm_parity(tmp_path: Path) -> None:
    # 1. Region.to_native raises ValueError on native-ruler out-of-bounds pixels instead of silent clamping
    rgb = np.zeros((100, 120, 3), dtype=np.uint8)
    depth = np.full((100, 120), 0.5, dtype=np.float32)
    K = [[100.0, 0.0, 60.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
    _write_test_capture(tmp_path / "obs_reg", "call_001", camera="cam", rgb=rgb, depth=depth, intrinsic=K, transform_4x4=np.eye(4).tolist())
    fr = load_capture("cam", "call_001", obs_dir=tmp_path / "obs_reg")
    roi = fr.crop_region((40, 20, 60, 40), zoom=3)  # crop-local is 60x60
    assert roi.to_native((3, 3)) == (41, 21)
    with pytest.raises(ValueError, match="crop-local bounds"):
        roi.to_native((50, 75))  # out of [0, 60)

    # 2. Live loopback verifying MCP schema enforcement, override auto-promotion, custom guards, auto-staged robot_sdk & traces
    dev = FakeFR3Device(has_ft_sensor=True, dual_arm=False)
    eng = RealControlEngine(dev, armed=True)
    srv = NucControlServer(eng, host="127.0.0.1", port=0, supervision_hz=120.0, state_push_hz=50.0)
    h, p = srv.start()
    cli = NucControlClient(h, p)
    cli.connect()
    try:
        be = RealRobotBackend(
            episode_id="schema",
            task_prompt="verify schema",
            workspace_dir=tmp_path / "desk_c",
            nuc_client=cli,
            python_bin=sys.executable,
        )
        mcp = build_real_control_v1_server(be)
        # Auto-staged robot_sdk exists on Turn 1!
        assert (tmp_path / "desk_c" / "robot_sdk").exists()
        # Signed command convention documented in robot_spec.json & force_target_n max == 30.0
        assert be.robot_spec["force_sensor"]["command_sign_convention"].startswith("robot_on_env_in_world")
        sc_props = be.tool_schemas()["set_controller"]["properties"]
        assert sc_props["force_target_n"]["maximum"] == 30.0
        assert sc_props["force_target_n"]["minimum"] == 0.0
        assert sc_props["rate_hz"]["minimum"] == 5.0

        # MCP schema validation rejects unknown top-level max_force_n or stiffness typo!
        bad_ex = asyncio.run(mcp.call_tool("execute", {"ee_poses": [{"pos": [0.45, 0.0, 0.35]}], "max_force_n": 3.0}))
        assert bad_ex.is_error and "'max_force_n'" in bad_ex.content[0].text
        bad_sc = asyncio.run(mcp.call_tool("set_controller", {"mode": "osc", "stiffness": [100, 100, 100]}))
        assert bad_sc.is_error and "'stiffness'" in bad_sc.content[0].text
        bad_rate = asyncio.run(mcp.call_tool("set_controller", {"mode": "custom", "inner_mode": "cartesian_impedance", "rate_hz": 2.0, "code": "def compute_action(o,g): return {'stop': True}"}))
        assert bad_rate.is_error and "rate_hz" in bad_rate.content[0].text and "5.0" in bad_rate.content[0].text

        # Default joint_traj + per-call Cartesian override auto-promotes to cartesian_impedance & rolls back!
        r_prom = asyncio.run(mcp.call_tool("execute", {"ee_poses": [{"pos": [0.45, 0.0, 0.35], "duration_s": 0.2}], "kp_pos": [300, 300, 120], "duration_s": 2.0}))
        assert not r_prom.is_error, r_prom.content[0].text
        d_prom = json.loads(r_prom.content[0].text)
        assert d_prom["state"]["machine_state"] == "IDLE"
        assert be._active_controller["mode"] == "joint_traj"  # auto-rolled back!
        # Trace includes signed wrench_world_n_nm + wrench_valid + gripper_width_m
        tr = np.load(tmp_path / "desk_c" / "traces" / f"trace_{d_prom['segment']:04d}.npz", allow_pickle=False)
        assert "wrench_world_n_nm" in tr.files and "wrench_valid" in tr.files and "gripper_width_m" in tr.files

        # Custom policy returning wrong inner_mode key fails right at set_controller dry-run!
        bad_inner = asyncio.run(mcp.call_tool("set_controller", {
            "mode": "custom", "inner_mode": "cartesian_impedance",
            "code": "def compute_action(obs, goal):\n    return {'q_target': obs['q']}\n",
        }))
        assert bad_inner.is_error and "joint target" in bad_inner.content[0].text

        # Custom policy reading obs['ee_jacobian'] & sdk.gripper_world_bounds(obs) succeeds on live 50 Hz push!
        dev_jac_code = (
            "from control_math import gripper_world_bounds\n"
            "def compute_action(obs, goal):\n"
            "    gb = gripper_world_bounds(obs)\n"
            "    assert gb is not None, 'ETA_ROBOT_SPEC_PATH missing'\n"
            "    if obs['step'] >= 2:\n"
            "        return {'stop': True, 'reason': 'gb_ok'}\n"
            "    return {'pos': obs['ee_pos_m']}\n"
        )
        ok_sc = asyncio.run(mcp.call_tool("set_controller", {"mode": "custom", "inner_mode": "cartesian_impedance", "rate_hz": 25.0, "code": dev_jac_code}))
        assert not ok_sc.is_error, ok_sc.content[0].text
        # Mixing built-in ee_poses with custom_goal is still rejected, while standalone ee_poses auto-promotes
        # cleanly for that single segment and keeps the loaded custom policy alive for the next custom_goal!
        bad_mix = asyncio.run(mcp.call_tool("execute", {"ee_poses": [{"pos": [0.45, 0.0, 0.35]}], "custom_goal": {}, "duration_s": 1.0}))
        assert bad_mix.is_error and "custom_goal" in bad_mix.content[0].text
        ok_interleave = asyncio.run(mcp.call_tool("execute", {"ee_poses": [{"pos": [0.45, 0.0, 0.35]}], "duration_s": 1.5}))
        assert not ok_interleave.is_error, ok_interleave.content[0].text
        # Genuine custom_goal still succeeds with gripper_world_bounds(obs) inside sandbox cwd!
        ok_cust = asyncio.run(mcp.call_tool("execute", {"custom_goal": {}, "duration_s": 2.0}))
        assert not ok_cust.is_error, ok_cust.content[0].text
        assert json.loads(ok_cust.content[0].text)["stop_trigger"] == "gb_ok"
        be.close()
    finally:
        cli.close()
        srv.close()

    # 3. Piper non-FT dual-arm prompt & MCP descriptions never advertise FR3-only compliance/hybrid_force
    dev_p = FakeFR3Device(has_ft_sensor=False, dual_arm=True)
    eng_p = RealControlEngine(dev_p, armed=True)
    srv_p = NucControlServer(eng_p, host="127.0.0.1", port=0)
    hp, pp = srv_p.start()
    cli_p = NucControlClient(hp, pp)
    cli_p.connect()
    try:
        be_p = RealRobotBackend(episode_id="piper_honest", task_prompt="piper", workspace_dir=tmp_path / "desk_p", nuc_client=cli_p, python_bin=sys.executable)
        mcp_p = build_real_control_v1_server(be_p)
        p_prompt = be_p.system_prompt()
        assert "local tool-frame compliance" not in p_prompt and "feedforward wrench" not in p_prompt
        p_tools = {t.name: t.description for t in asyncio.run(mcp_p.list_tools())}
        assert "hybrid force" not in p_tools["set_controller"] and "settled" not in p_tools["execute"]
        assert "cartesian_stiffness" not in be_p.tool_schemas()["set_controller"]["properties"]
        # Per-arm 6-DoF JSON q_waypoints_path works cleanly for dual_arm={"arm": "left"}!
        (tmp_path / "desk_p" / "left_plan.json").write_text(json.dumps([[0.0] * 6, [0.0] * 6]))
        r_p = asyncio.run(mcp_p.call_tool("execute", {"dual_arm": {"arm": "left"}, "q_waypoints_path": "left_plan.json", "duration_s": 2.0}))
        assert not r_p.is_error, r_p.content[0].text
        be_p.close()
    finally:
        cli_p.close()
        srv_p.close()


def test_streaming_gripper_and_force_guards() -> None:
    # 1. custom(inner_mode='hybrid_force') routes exclusively through _step_hybrid_force (never bypasses probe anchor!)
    t_hf = [1_000_000_000]
    dev_hf = FakeFR3Device()
    dev_hf.ee_pos = np.array([0.45, 0.0, 0.35], dtype=np.float64)
    seen_hf: list[tuple[np.ndarray, np.ndarray]] = []
    orig_upd = dev_hf.update_cartesian_target

    def _rec_hf(pos_world, quat_wxyz, **kwargs):
        seen_hf.append((np.asarray(pos_world, dtype=np.float64).copy(), np.asarray(kwargs.get("wrench_world_ff") if kwargs.get("wrench_world_ff") is not None else np.zeros(6), dtype=np.float64).copy()))
        orig_upd(pos_world, quat_wxyz, **kwargs)

    dev_hf.update_cartesian_target = _rec_hf  # type: ignore[method-assign]
    eng_hf = RealControlEngine(dev_hf, clock_ns=lambda: t_hf[0], armed=True)
    eng_hf.configure({"mode": "custom", "inner_mode": "hybrid_force", "force_axis": "-z", "force_target_n": 6.0})
    eng_hf.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    for _ in range(4):
        t_hf[0] += 10_000_000
        sid = eng_hf.sample_state()["sample_id"]
        # Custom policy commands far-down Z (0.15) & raw wrench_ff (-10N) pre-contact: MUST stay anchored at ~0.35 with 0N ff!
        eng_hf.update_streaming(1, {"sample_id": sid, "action": {"pos": [0.46, 0.0, 0.15], "wrench_ff": [0.0, 0.0, -10.0, 0.0, 0.0, 0.0]}})
        assert eng_hf.step_supervision() is None
    assert len(seen_hf) == 4  # ONLY _step_hybrid_force called update_cartesian_target (never update_streaming!)
    for p_cmd, ff_cmd in seen_hf:
        assert abs(float(p_cmd[2]) - 0.35) < 0.005  # anchored at probe_anchor_pos (no 302mm plunge!)
        assert float(np.linalg.norm(ff_cmd)) == 0.0  # zero pre-contact feedforward!
    eng_hf.stop_segment(reason="requested_stop")

    # 2. Gripper epoch cancels BEFORE blocking stop_graceful (no queued open during FAULT) + hung gripper blocks seg 2!
    dev_q = FakeFR3Device()
    g1_entered = threading.Event()
    g1_release = threading.Event()
    g_calls: list[float] = []

    def _hang_grip(w: float) -> dict[str, Any]:
        g_calls.append(float(w))
        if len(g_calls) == 1:
            g1_entered.set()
            g1_release.wait(timeout=3.0)
        return {"gripper_width_m": w}

    dev_q.set_gripper = _hang_grip  # type: ignore[method-assign]
    eng_q = RealControlEngine(dev_q, armed=True)
    eng_q._quiesce_streaming_gripper = lambda timeout_s=0.05: (eng_q._cancel_streaming_gripper(), eng_q._grip_idle_evt.wait(timeout=0.05))[1]  # type: ignore[method-assign]
    eng_q.configure({"mode": "custom", "inner_mode": "osc"})
    eng_q.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    eng_q.update_streaming(1, {"action": {"pos": [0.45, 0.0, 0.35], "gripper": 0.01}})
    assert g1_entered.wait(timeout=0.5)
    eng_q.update_streaming(1, {"action": {"pos": [0.45, 0.0, 0.35], "gripper": 0.085}})  # queued open
    res_q = eng_q.stop_segment(reason="requested_stop")
    assert "gripper_quiesce_timeout" in res_q["guard_events"]
    # Segment 2 MUST refuse to start while segment 1's gripper command is still physically running!
    with pytest.raises(EngineError, match="still in flight"):
        eng_q.start_segment(2, {"goal": {"ee_poses": [{"pos": [0.45, 0.0, 0.35]}]}, "duration_s": 2.0})
    g1_release.set()
    assert eng_q._grip_idle_evt.wait(timeout=1.0)
    assert g_calls == [0.01]  # queued 0.085 was cancelled before stop_graceful and NEVER executed!

    # 3. 100 Hz streaming updates allow virtual-attractor offsets (e.g. 4 cm) unthrottled while clamping gross jumps (> 15 cm)!
    t_100 = [1_000_000_000]
    dev_100 = FakeFR3Device()
    dev_100.ee_pos = np.array([0.45, 0.0, 0.35], dtype=np.float64)
    eng_100 = RealControlEngine(dev_100, clock_ns=lambda: t_100[0], armed=True)
    eng_100.configure({"mode": "custom", "inner_mode": "osc"})
    eng_100.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    t_100[0] += 5_000_000
    assert eng_100.step_supervision() is None  # advances last_step_ns independently!
    t_100[0] += 5_000_000  # 10 ms since start_ns
    sid_100 = eng_100.sample_state()["sample_id"]
    # 4 cm virtual-spring offset is passed straight through (no 3 mm crawl throttle!)
    eng_100.update_streaming(1, {"sample_id": sid_100, "action": {"pos": [0.49, 0.0, 0.35]}})
    assert float(dev_100.ee_pos[0]) == pytest.approx(0.49, abs=1e-4)
    # 30 cm gross jump is still clamped to max_streaming_pos_jump_m (15 cm)
    t_100[0] += 10_000_000
    sid_100b = eng_100.sample_state()["sample_id"]
    eng_100.update_streaming(1, {"sample_id": sid_100b, "action": {"pos": [0.79, 0.0, 0.35]}})
    assert float(dev_100.ee_pos[0]) == pytest.approx(0.64, abs=1e-4)  # 0.49 + 0.15 = 0.64
    eng_100.stop_segment(reason="requested_stop")

    # 4. Streaming gripper serial disconnect exception is surfaced immediately — both in step_supervision AND direct stop/stop_graceful!
    dev_err = FakeFR3Device()

    def _broken_grip(w: float) -> dict[str, Any]:
        raise OSError("serial disconnected")

    dev_err.set_gripper = _broken_grip  # type: ignore[method-assign]
    eng_err = RealControlEngine(dev_err, armed=True)
    eng_err.configure({"mode": "custom", "inner_mode": "osc"})
    eng_err.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    eng_err.update_streaming(1, {"action": {"pos": [0.45, 0.0, 0.35], "gripper": 0.0}})
    assert eng_err._grip_idle_evt.wait(timeout=1.0)
    res_err = eng_err.step_supervision()
    assert res_err is not None and res_err["stop_trigger"] == "gripper_error"
    assert "serial disconnected" in str(res_err["error"])
    assert any("gripper_error:" in g for g in res_err["guard_events"])
    # Direct stop=True after gripper disconnect AND disconnect occurring during stop_graceful() both surface gripper_error!
    eng_err.start_segment(2, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    eng_err.update_streaming(2, {"action": {"pos": [0.45, 0.0, 0.35], "gripper": 0.0}})
    assert eng_err._grip_idle_evt.wait(timeout=1.0)
    res_dir = eng_err.update_streaming(2, {"action": {"stop": True}})["result"]
    assert res_dir["stop_trigger"] == "gripper_error" and "serial disconnected" in str(res_dir["error"])
    # Exception raised WHILE stop_graceful() is running (after epoch bump) is also captured!
    g_go = threading.Event()
    g_in = threading.Event()

    def _late_broken_grip(w: float) -> dict[str, Any]:
        g_in.set()
        g_go.wait(timeout=2.0)
        raise OSError("usb unplugged mid-stop")

    dev_err.set_gripper = _late_broken_grip  # type: ignore[method-assign]
    orig_sg = dev_err.stop_graceful

    def _sg_release() -> dict[str, Any]:
        g_go.set()
        return orig_sg()

    dev_err.stop_graceful = _sg_release  # type: ignore[method-assign]
    eng_err.start_segment(3, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    eng_err.update_streaming(3, {"action": {"pos": [0.45, 0.0, 0.35], "gripper": 0.0}})
    assert g_in.wait(timeout=1.0)
    res_mid = eng_err.stop_segment(reason="custom_stop")
    assert res_mid["stop_trigger"] == "gripper_error" and "usb unplugged mid-stop" in str(res_mid["error"])

    # 5. Persistent osc + execute(q_target, kp_joint) promotes to joint_pd with requested gains (never drops gains into joint_traj!)
    dev_ov = FakeFR3Device()
    eng_ov = RealControlEngine(dev_ov, armed=True)
    eng_ov.configure({"mode": "osc"})
    rep_ov = eng_ov.start_segment(
        1,
        {"goal": {"q_target": list(FR3_Q_HOME_RAD)}, "overrides": {"kp_joint": [90.0] * 7}, "duration_s": 2.0},
    )
    assert rep_ov["effective_mode"] == "joint_pd"
    assert eng_ov._active is not None and eng_ov._active.config_snapshot.kp_joint == [90.0] * 7
    eng_ov.stop_segment(reason="requested_stop")
    assert eng_ov._config.mode == "osc"  # persistent mode preserved!
    with pytest.raises(EngineError, match="Cartesian per-call overrides cannot be used with joint targets"):
        eng_ov.start_segment(
            2,
            {"goal": {"q_target": list(FR3_Q_HOME_RAD)}, "overrides": {"kp_pos": [200.0, 200.0, 200.0]}, "duration_s": 2.0},
        )


def test_controller_limits_and_sdk_coordinates(tmp_path: Path) -> None:
    # 1. Instant downward gain softening vs slew-limited upward stiffening
    now = [1_000_000_000]
    dev = FakeFR3Device()
    eng = RealControlEngine(dev, clock_ns=lambda: now[0], armed=True)
    eng.configure({"mode": "custom", "inner_mode": "osc", "kp_pos": [500.0, 500.0, 500.0]})
    eng.start_segment(1, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    now[0] += 20_000_000
    sid = eng.sample_state()["sample_id"]
    eng.update_streaming(1, {"sample_id": sid, "action": {"pos": [0.45, 0.0, 0.35], "gains": {"kp_pos": [50.0, 50.0, 50.0]}}})
    assert eng._active is not None and np.allclose(eng._active.last_gains["kp_pos"], [50.0, 50.0, 50.0])  # instant softening!
    now[0] += 20_000_000
    sid = eng.sample_state()["sample_id"]
    eng.update_streaming(1, {"sample_id": sid, "action": {"pos": [0.45, 0.0, 0.35], "gains": {"kp_pos": [500.0, 500.0, 500.0]}}})
    assert float(eng._active.last_gains["kp_pos"][0]) < 100.0  # upward stiffening stays slew-limited!
    eng.stop_segment(reason="requested_stop")

    # 1b. High OSC per-call gain override (up to 1500 / 1200 s^-2) passes unclamped for real-FR3 stiction tuning
    eng.configure({"mode": "osc"})
    rep_hi = eng.start_segment(
        10,
        {
            "goal": {"ee_poses": [{"pos": [0.45, 0.0, 0.35]}]},
            "overrides": {"kp_pos": [1200.0, 1200.0, 1200.0], "kp_ori": [900.0, 900.0, 900.0]},
            "duration_s": 2.0,
        },
    )
    assert rep_hi["clamped_fields"] == []
    assert eng._active is not None and eng._active.config_snapshot.kp_pos == [1200.0, 1200.0, 1200.0]
    assert eng._active.config_snapshot.kp_ori == [900.0, 900.0, 900.0]
    eng.stop_segment(reason="requested_stop")

    # 2. hybrid_force preserves tangential force + 3D torque in wrench_ff, projects out only normal axis,
    #    and built-in hybrid_force ee_poses returns target_reached once waypoints finish while in contact.
    seen_ff: list[np.ndarray] = []
    orig_upd = dev.update_cartesian_target

    def _rec_upd(pos_world, quat_wxyz, **kwargs):
        ff = kwargs.get("wrench_world_ff")
        seen_ff.append(np.zeros(6) if ff is None else np.asarray(ff, dtype=np.float64).copy())
        orig_upd(pos_world, quat_wxyz, **kwargs)

    dev.update_cartesian_target = _rec_upd  # type: ignore[method-assign]
    dev.ee_pos = np.array([0.45, 0.0, 0.35], dtype=np.float64)
    dev.wrench_world = np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0])  # in contact along -z
    eng.configure({"mode": "custom", "inner_mode": "hybrid_force", "force_axis": "-z", "force_target_n": 6.0})
    eng.start_segment(2, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    now[0] += 10_000_000
    sid = eng.sample_state()["sample_id"]
    eng.update_streaming(2, {"sample_id": sid, "action": {"pos": [0.45, 0.0, 0.35], "wrench_ff": [3.0, -2.0, -9.0, 0.5, 0.0, 1.0]}})
    assert eng.step_supervision() is None  # confirms contact & starts 0.2s feedforward ramp
    now[0] += 120_000_000
    sid = eng.sample_state()["sample_id"]
    eng.update_streaming(2, {"sample_id": sid, "action": {"pos": [0.45, 0.0, 0.35], "wrench_ff": [3.0, -2.0, -9.0, 0.5, 0.0, 1.0]}})
    now[0] += 120_000_000
    sid = eng.sample_state()["sample_id"]
    eng.update_streaming(2, {"sample_id": sid, "action": {"pos": [0.45, 0.0, 0.35], "wrench_ff": [3.0, -2.0, -9.0, 0.5, 0.0, 1.0]}})
    assert eng.step_supervision() is None  # ramp == 1.0
    assert seen_ff[-1][0] == pytest.approx(3.0, abs=1e-4)
    assert seen_ff[-1][1] == pytest.approx(-2.0, abs=1e-4)
    assert seen_ff[-1][2] == pytest.approx(-6.0, abs=1e-4)  # normal axis comes from force_target_n=-6N, not raw -9N!
    assert seen_ff[-1][5] == pytest.approx(1.0, abs=1e-4)
    eng.stop_segment(reason="requested_stop")

    # 3. {"stop": True, "gripper": ...}, custom reason + post-move gripper, user_force_guard touch-to-grasp, stop_on_settle=False
    grip_log: list[float] = []
    dev.set_gripper = lambda w: (grip_log.append(float(w)), {"gripper_width_m": float(w)})[1]  # type: ignore[method-assign]
    eng.configure({"mode": "custom", "inner_mode": "osc"})
    eng.start_segment(3, {"goal": {"custom_goal": {}}, "duration_s": 5.0})
    now[0] += 10_000_000
    res_sg = eng.update_streaming(3, {"action": {"stop": True, "reason": "aligned", "gripper": 0.01}})["result"]
    assert res_sg["stop_trigger"] == "aligned"
    assert grip_log == [0.01]

    grip_log.clear()
    eng.start_segment(4, {"goal": {"custom_goal": {}, "gripper": 0.02}, "duration_s": 5.0})
    now[0] += 10_000_000
    res_cg = eng.update_streaming(4, {"action": {"stop": True, "reason": "centered"}})["result"]
    assert res_cg["stop_trigger"] == "centered"
    assert res_cg["gripper_result"] is not None and grip_log == [0.02]

    grip_log.clear()
    eng.configure({"mode": "osc"})
    dev.wrench_world = np.array([0.0, 0.0, 12.0, 0.0, 0.0, 0.0])
    eng.start_segment(5, {"goal": {"ee_poses": [{"pos": [0.45, 0.0, 0.25]}], "gripper": 0.0}, "duration_s": 5.0, "stop_conditions": {"max_force_n": 8.0}})
    now[0] += 10_000_000
    res_fg = eng.step_supervision()
    assert res_fg is not None and res_fg["stop_trigger"] == "user_force_guard"
    assert res_fg["gripper_result"] is not None and grip_log == [0.0]

    # joint_pd with ee_poses solves IK instead of holding motionless!
    dev.wrench_world = np.zeros(6)
    dev.solve_fk_and_jacobian = lambda q_arr: (
        np.array([0.45 + float(q_arr[0]), float(q_arr[1]), 0.35 + float(q_arr[2])], dtype=np.float64),
        np.diag([1.0, -1.0, -1.0]),
        np.vstack([np.hstack([np.eye(3), np.zeros((3, 4))]), np.zeros((3, 7))]),
    )  # type: ignore[attr-defined]
    eng.configure({"mode": "joint_pd"})
    eng.start_segment(6, {"goal": {"ee_poses": [{"pos": [0.50, 0.05, 0.35]}]}, "duration_s": 3.0})
    assert eng._active is not None and len(eng._active.q_waypoints) == 1
    assert float(eng._active.q_waypoints[0][0]) == pytest.approx(0.05, abs=1e-3)
    assert float(eng._active.q_waypoints[0][1]) == pytest.approx(0.05, abs=1e-3)
    eng.stop_segment(reason="requested_stop")

    # 4. MCP schema ignores optional None/null fields + dry-run tolerates goal['key'] KeyError + rate_hz=5.0 + euler_xyz & {} action
    srv = NucControlServer(eng, host="127.0.0.1", port=0, supervision_hz=120.0, state_push_hz=50.0)
    h, p = srv.start()
    cli = NucControlClient(h, p)
    cli.connect()
    try:
        be = RealRobotBackend(
            episode_id="limits",
            task_prompt="verify relaxations",
            workspace_dir=tmp_path / "desk_ad",
            nuc_client=cli,
            python_bin=sys.executable,
        )
        mcp = build_real_control_v1_server(be)
        # LLM emitting explicit null for optional fields succeeds
        r_null = asyncio.run(mcp.call_tool("set_controller", {"mode": "joint_traj", "relative_dynamics_factor": 0.35, "kp_pos": None}))
        assert not r_null.is_error, r_null.content[0].text
        # Policy indexing goal['target_z'] passes dry-run (KeyError tolerated), accepts euler_xyz & {} hold, and runs at 5 Hz!
        code_5hz = (
            "def compute_action(obs, goal):\n"
            "    tz = goal['target_z']\n"
            "    if obs['step'] == 0:\n"
            "        return {}\n"
            "    if obs['step'] == 1:\n"
            "        return {'pos': [0.45, 0.0, tz], 'euler_xyz': [3.14159, 0.0, 0.0]}\n"
            "    return {'stop': True, 'reason': 'ok_5hz'}\n"
        )
        r_sc = asyncio.run(mcp.call_tool("set_controller", {"mode": "custom", "inner_mode": "osc", "rate_hz": 5.0, "code": code_5hz}))
        assert not r_sc.is_error, r_sc.content[0].text
        r_ex = asyncio.run(mcp.call_tool("execute", {"custom_goal": {"target_z": 0.35}, "duration_s": 3.0}))
        assert not r_ex.is_error, r_ex.content[0].text
        assert json.loads(r_ex.content[0].text)["stop_trigger"] == "ok_5hz"
        be.close()
    finally:
        cli.close()
        srv.close()

    # 5. Region.to_native allows ±0.5 px subpixel boundary tolerance & Region.at_native helper works
    rgb = np.zeros((100, 120, 3), dtype=np.uint8)
    depth = np.full((100, 120), 0.5, dtype=np.float32)
    K = [[100.0, 0.0, 60.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
    _write_test_capture(tmp_path / "obs_sub", "call_001", camera="cam", rgb=rgb, depth=depth, intrinsic=K, transform_4x4=np.eye(4).tolist())
    fr = load_capture("cam", "call_001", obs_dir=tmp_path / "obs_sub")
    roi = fr.crop_region((40, 20, 60, 40), zoom=3)  # crop-local 60x60
    assert roi.to_native((60.0, 60.0)) == (59, 39)
    assert roi.to_native((-0.4, 0.0)) == (40, 20)
    assert roi.at_native(41, 21) is not None


@pytest.fixture
def reply_backend(tmp_path):
    client = NucControlClient()
    client._rpc = Mock(return_value={})
    client.get_capabilities = FakeFR3Device().get_capabilities
    return RealRobotBackend(episode_id="reply", task_prompt="Move", workspace_dir=tmp_path, nuc_client=client)


@pytest.mark.parametrize("error", [None, "hardware stop failed"])
def test_submit_fences_queued_execute_and_shares_stop(reply_backend, error):
    backend = reply_backend
    client = backend.nuc
    client.stop = Mock(return_value={"stop_trigger": "episode_submit", "error": error})
    client.start = Mock(side_effect=[{}, {"immediate_result": {}}])

    async def run():
        # The first execute yields with the lock held. The second queues before either submit.
        active, queued, first, second = await asyncio.gather(
            backend.execute({}), backend.execute({}), backend.submit(), backend.submit(), return_exceptions=True,
        )
        assert active[0]["stop_trigger"] == "episode_submit"
        client.start.assert_called_once()
        client.stop.assert_called_once_with(1, reason="episode_submit")
        assert isinstance(queued, RuntimeError) and "submitted" in str(queued)
        if error:
            assert all(isinstance(exc, RuntimeError) and error in str(exc) for exc in (first, second))
            client.stop.return_value = {"error": None}
            assert (await backend.submit())[0]["status"] == "submitted"
            assert client.stop.call_count == 2
        else:
            assert [first[0]["status"], second[0]["status"]] == ["submitted", "already_submitted"]

    asyncio.run(run())


def test_signal_stop_fences_motion_without_submit(reply_backend):
    client = reply_backend.nuc
    client.stop = Mock(return_value={"stop_trigger": "signal_stop"})

    async def run():
        motion = asyncio.create_task(reply_backend.execute({}))
        await asyncio.sleep(0)
        reply_backend.request_stop("signal_stop")
        result, _ = await motion
        assert result["stop_trigger"] == "signal_stop"
        with pytest.raises(RuntimeError, match="submitted"):
            await reply_backend.execute({})
        client.stop.assert_called_once_with(1, reason="signal_stop")
        assert not client._segment_results

    asyncio.run(run())


def test_cancelled_execute_retires_pending_submit(reply_backend):
    async def run():
        motion = asyncio.create_task(reply_backend.execute({}))
        submit = asyncio.create_task(reply_backend.submit())
        await asyncio.sleep(0)
        assert reply_backend._submit_stop is not None
        motion.cancel()
        with pytest.raises(asyncio.CancelledError):
            await motion
        assert (await submit)[0]["status"] == "submitted"
        assert reply_backend._submit_stop is None and not reply_backend.nuc._segment_results

    asyncio.run(run())


def test_reply_only_stops_retire_queues_and_ignore_late_results(reply_backend):
    client = reply_backend.nuc
    client.renew = Mock(side_effect=NucClientError("rejected"))
    client.stop = Mock(return_value={"stop_trigger": "stream_error", "error": None})

    async def run():
        for _ in range(100):
            result, _ = await reply_backend.execute({})
            assert result["error"] == "rejected"

    asyncio.run(run())
    assert client.stop.call_count == 100 and not client._segment_results
    late = make_event(event="result", session="test", segment=100, body={"segment": 100})
    client._sock = Mock()
    client._sock.recv.side_effect = [encode_message(late), b""]
    client._rx_loop()
    assert not client._segment_results


@pytest.mark.parametrize("custom", [False, True])
def test_controller_error_preserves_hardware_stop_failure(reply_backend, custom):
    client = reply_backend.nuc
    client.stop = Mock(return_value={"error": "hardware stop failed"})
    if custom:
        reply_backend._active_controller = {"mode": "custom"}
        reply_backend._custom_policy = Mock()
        reply_backend._custom_policy.evaluate_action.side_effect = CustomControllerError("rejected")
    else:
        client.renew = Mock(side_effect=NucClientError("rejected"))
    result, _ = asyncio.run(reply_backend.execute({}))
    assert result["error"] == "hardware stop failed"


def test_stream_rejection_and_submit_keep_first_terminal_trace(tmp_path, monkeypatch):
    dev = FakeFR3Device()
    dev.wrench_world[2] = 4.5
    engine = RealControlEngine(dev, armed=True)
    server = NucControlServer(engine, host="127.0.0.1", port=0)
    client = NucControlClient(*server.start())
    client.connect()
    backend = RealRobotBackend(episode_id="preempt", task_prompt="Move", workspace_dir=tmp_path, nuc_client=client)
    waits = []
    pop = client.pop_segment_result

    def record_wait(segment, *, timeout_s):
        waits.append(timeout_s)
        return pop(segment, timeout_s=timeout_s)

    monkeypatch.setattr(client, "pop_segment_result", record_wait)

    async def run():
        await backend.set_controller({
            "mode": "custom", "inner_mode": "osc", "rate_hz": 30,
            "code": "def compute_action(obs, goal):\n"
                    "    return {'pos': [0.95, 0, 0.26] if obs['step'] else obs['ee_pos_m']}",
        })
        rejected, _ = await backend.execute({"custom_goal": {}, "duration_s": 2})
        assert waits[-1] == 0 and max(waits) < 0.1
        assert rejected["stop_trigger"] == "stream_error" and "outside workspace" in rejected["error"]
        assert engine.machine_state == "IDLE" and dev.stop_calls == 1

        await backend.set_controller({"mode": "osc"})
        running = asyncio.create_task(backend.execute({"ee_poses": [{"pos": [0.6, 0, 0.35]}], "duration_s": 6}))
        await asyncio.sleep(0.08)
        submitted, _ = await asyncio.wait_for(backend.submit(), timeout=0.4)
        result, _ = await running
        assert submitted["segment"] == result["segment"] == 2 and dev.stop_calls == 2
        assert result["stop_trigger"] == "episode_submit" and result["force_peak_n"] == 4.5
        trace = sdk.read_segment(2, metadata_path=tmp_path / "obs/episode_metadata.json")
        assert len(trace["q"]) == result["steps_executed"] > 0
        assert max(trace["force_norm_n"]) == result["force_peak_n"]

    try:
        asyncio.run(run())
    finally:
        backend.close()
        client.close()
        server.close()


def test_renew_rejection_preserves_already_terminal_result(tmp_path, monkeypatch):
    dev = FakeFR3Device()
    engine = RealControlEngine(dev, armed=True)
    renew = engine.renew_lease

    def expire_at_renew(*args, **kwargs):
        engine._active.lease_deadline_ns = 0
        return renew(*args, **kwargs)

    monkeypatch.setattr(engine, "renew_lease", expire_at_renew)
    server = NucControlServer(engine, host="127.0.0.1", port=0)
    client = NucControlClient(*server.start())
    client.connect()
    backend = RealRobotBackend(episode_id="expired", task_prompt="Move", workspace_dir=tmp_path, nuc_client=client)
    try:
        asyncio.run(backend.set_controller({"mode": "osc"}))
        result, _ = asyncio.run(backend.execute({"ee_poses": [{"pos": [0.6, 0, 0.35]}], "duration_s": 2}))
        assert result["stop_trigger"] == "deadman_timeout" and dev.stop_calls == 1
    finally:
        backend.close()
        client.close()
        server.close()


@pytest.mark.parametrize("depth,grip,trigger", [
    (0.038, 0.085, "force_reached"), (0.038, None, "force_reached"), (0.003, 0.085, "target_reached"),
])
def test_hybrid_wipe_and_post_move_grip_require_distinct_completion(depth, grip, trigger):
    now = [1_000_000_000]
    dev = FakeFR3Device()
    dev.gripper_width = 0.01
    dev.wrench_world[2] = 5
    eng = RealControlEngine(dev, armed=True, clock_ns=lambda: now[0])
    eng.configure({"mode": "hybrid_force", "force_target_n": 5})
    pose = {"pos": [0.5, 0, 0.35 - depth], "duration_s": 0.3}
    eng.start_segment(1, {"goal": {"ee_poses": [pose], "gripper": grip}, "duration_s": 2})
    for _ in range(5):
        now[0] += 100_000_000
        eng.renew_lease(1)
        result = eng.step_supervision()
        if result is not None:
            break
    assert result["stop_trigger"] == trigger
    np.testing.assert_allclose(dev.ee_pos, [0.5, 0, 0.35])
    assert dev.gripper_target == (grip if trigger == "target_reached" else None)


@pytest.mark.parametrize("target", [0, 1, 2])
def test_hybrid_contact_loss_at_final_waypoint_blocks_grip(target):
    now = 1_000_000_000
    dev = FakeFR3Device()
    dev.gripper_width = 0.01
    dev.wrench_world[2] = 1
    eng = RealControlEngine(dev, armed=True, clock_ns=lambda: now)
    eng.configure({"mode": "hybrid_force", "force_target_n": target})
    pose = {"pos": [0.5, 0, 0.35], "duration_s": 0.3}
    eng.start_segment(1, {"goal": {"ee_poses": [pose], "gripper": 0.085},
                          "stop_conditions": {"stop_on_contact_lost": True}})
    for tick in range(1, 8):
        now += 100_000_000
        if tick == 4:
            dev.wrench_world[2] = 0
        eng.renew_lease(1)
        result = eng.step_supervision()
        if tick < 7:
            assert result is None
    assert result["stop_trigger"] == "contact_lost"
    assert dev.gripper_target is None


@pytest.mark.parametrize("stiffness,reprobe", [(2000, False), (5000, True)])
def test_hybrid_16mm_drop_mutes_only_normal_feedforward_until_recontact(stiffness, reprobe):
    now = [1_000_000_000]
    dev = FakeFR3Device()
    dev.spring_k_n_m = stiffness
    dev.spring_z_m = dev.ee_pos[2] + 10 / stiffness
    eng = RealControlEngine(dev, armed=True, clock_ns=lambda: now[0])
    eng.configure({"mode": "hybrid_force", "force_target_n": 10, "admittance_damping_ns_m": 200,
                   "wrench_ff": [3, 0, -8, 0, 0.5, 0]})
    eng.start_segment(1, {"goal": {}, "duration_s": 3})

    def tick():
        now[0] += 10_000_000
        eng.renew_lease(1)
        assert eng.step_supervision() is None
        return dev.updated_cartesian[-1]["wrench_world_ff"]

    for _ in range(22):
        ff = tick()
    assert ff[2] == -10
    dev.spring_z_m -= 0.016
    for _ in range(20):
        np.testing.assert_allclose(tick(), [3, 0, 0, 0, 0.5, 0])
    for _ in range(60):
        ff = tick()
    assert ff[2] == -10
    result = eng.stop_segment()
    assert ("contact_lost_reprobe" in result["guard_events"]) is reprobe
    assert result["force_peak_n"] == pytest.approx(10)


def test_hybrid_zero_force_and_exact_clamp_reporting():
    eng = RealControlEngine(FakeFR3Device(), armed=True)
    for value in (-1, float("nan")):
        with pytest.raises(EngineError, match="nonnegative"):
            eng.configure({"mode": "hybrid_force", "force_target_n": value})
    rep = eng.configure({"mode": "custom", "inner_mode": "hybrid_force", "force_target_n": 0,
                         "admittance_damping_ns_m": 99999, "admittance_stiffness_n_m": 99999})
    cfg = rep["active_controller"]
    assert cfg["force_target_n"] == 0 and cfg["admittance_damping_ns_m"] == 2000
    assert cfg["admittance_stiffness_n_m"] == 1000
    assert rep["clamped_fields"] == ["admittance_damping_ns_m", "admittance_stiffness_n_m"]
    assert eng.configure(cfg)["clamped_fields"] == []
    eng.start_segment(1, {"goal": {"custom_goal": {}}})
    for force in (0, 30, 31, 32):
        update = eng.update_streaming(1, {"action": {"force_target_n": force}})
        assert update["clamped_fields"] == (["force_target_n"] if force > 30 else [])
        assert eng._active.config_snapshot.force_target_n == min(force, 30)
    assert eng.stop_segment()["clamped_fields"] == ["force_target_n"]


def test_start_and_stream_clamps_survive_once_on_wire():
    now = 1_000_000_000
    eng = RealControlEngine(FakeFR3Device(), armed=True, clock_ns=lambda: now)
    eng.configure({"mode": "osc"})
    start = eng.start_segment(1, {
        "overrides": {"kp_pos": [99999] * 3},
        "goal": {"ee_poses": [{"pos": [0.6, 0, 0.35], "duration_s": 0.01}]},
    })
    assert start["clamped_fields"] == ["kp_pos", "waypoint_vel"]
    assert eng.stop_segment()["clamped_fields"] == start["clamped_fields"]

    eng.configure({"mode": "custom", "inner_mode": "hybrid_force"})
    eng.start_segment(2, {"goal": {"custom_goal": {}}, "duration_s": 60})
    for _ in range(5500):
        now += 10_000_000
        update = eng.update_streaming(2, {"action": {"wrench_ff": [999] * 6}})
    encode_message(make_reply(session="test", ack=5500, segment=2, ok=True, body=update))
    assert update["clamped_fields"] == eng.stop_segment()["clamped_fields"] == ["wrench_ff"]


def test_robotiq_activation_requires_authorized_arm(monkeypatch):
    driver = Mock()
    driver.isActivated.return_value = False
    driver.status.return_value = {}
    monkeypatch.setitem(sys.modules, "pyrobotiqgripper", Mock(RobotiqGripper=lambda port: driver))
    monkeypatch.setitem(sys.modules, "franky", Mock(__version__="2.1.0"))
    device = FR3HardwareAdapter()
    device.connect()
    try:
        engine = RealControlEngine(device, armed=False)
        driver.activate.assert_not_called()
        request = encode_message(make_request(op="arm", seq=1))
        assert not NucControlServer(engine)._dispatch_line(request)["ok"]
        driver.start.assert_not_called()
        driver.move.assert_not_called()
        server = NucControlServer(engine, allow_remote_arm=True)
        assert server._dispatch_line(request)["ok"]
        assert engine.arm()["machine_state"] == "IDLE"
        driver.activate.assert_called_once_with()
    finally:
        device._gripper.close()


def test_arm_failure_stays_disarmed():
    device = FakeFR3Device()
    device.activate_gripper = Mock(side_effect=[OSError("offline"), None])
    engine = RealControlEngine(device)
    with pytest.raises(EngineError, match="offline"):
        engine.arm()
    assert engine.machine_state == "DISARMED"
    assert RealControlEngine(device, armed=True).machine_state == "IDLE"
    assert device.activate_gripper.call_count == 2


def test_robotiq_move_error_is_never_replayed(monkeypatch):
    calls = []

    def move(position, speed, force, start=False):
        calls.append((position, speed, force, start))
        raise TypeError("after dispatch")

    driver = Mock(move=move)
    driver.status.return_value = {}
    monkeypatch.setitem(sys.modules, "pyrobotiqgripper", Mock(RobotiqGripper=lambda port: driver))
    gripper = Robotiq2F85Adapter()
    assert gripper.connect()
    try:
        with pytest.raises(RuntimeError, match="after dispatch"):
            gripper.move_to(0.0)
        assert calls == [(255, 180, 120, True)]
    finally:
        gripper.close()


def test_waypoint_file_preserves_detour_or_rejects_path(reply_backend):
    path = reply_backend.workspace_dir / "detour.npy"
    plan = np.zeros((257, 7))
    plan[128, 0] = 0.5
    np.save(path, plan)
    with pytest.raises(ValueError, match="257.*256"):
        reply_backend._load_q_waypoints_file(path.name)
    np.save(path, plan[:-1])
    np.testing.assert_array_equal(reply_backend._load_q_waypoints_file(path.name), plan[:-1])


def test_oversized_start_registers_no_reply_or_result():
    client = NucControlClient()
    client._sock = Mock()
    with pytest.raises(WireError, match="65536"):
        client.start(1, {"goal": {"custom_goal": {"text": "x" * 65536}}})
    client._sock.sendall.assert_not_called()
    assert not client._pending_replies and not client._segment_results


def test_dual_waypoints_fit_one_wire_frame():
    caps = FakeFR3Device(dual_arm=True).get_capabilities()
    props = build_real_v3_tool_schemas(caps)["execute"]["properties"]["dual_arm"]["properties"]
    row = [-1.2345678901234567e-100] * 6
    paths = {key: [row] * props[key]["maxItems"] for key in ("left_q_waypoints", "right_q_waypoints")}
    request = make_request(op="start", session="s" * 32, seq=1, segment=1, body={"goal": {"dual_arm": paths}})
    assert decode_message(encode_message(request)) == request


def test_rejected_custom_replacement_reaps_candidate_and_keeps_rate(reply_backend, monkeypatch):
    backend = reply_backend
    processes = []

    def spawn(*args, **kwargs):
        policy = SandboxedTorquePolicy(*args, **kwargs)
        processes.append(policy._proc)
        return policy

    monkeypatch.setattr("eta_runtime.real.pc2.backend.SandboxedTorquePolicy", spawn)
    params = {"mode": "custom", "inner_mode": "osc", "rate_hz": 100, "code": "def compute_action(o,g): return {}"}
    backend.nuc.configure = Mock(side_effect=[
        {"active_controller": {"mode": "custom", "rate_hz": 100}}, NucClientError("rejected"),
    ])
    try:
        asyncio.run(backend.set_controller(params))
        active = backend._custom_policy
        with pytest.raises(NucClientError, match="rejected"):
            asyncio.run(backend.set_controller({**params, "rate_hz": 5}))
        assert backend._custom_policy is active and backend._custom_rate_hz == 100
        assert [p.pid for p in processes if p.poll() is None] == [active.pid]
        assert not active.evaluate_action({}, {}).stop
    finally:
        backend.close()


def test_custom_validation_rejects_unrelated_key_error(reply_backend):
    code = "def compute_action(obs, goal): return {'pos': obs['typo']}"
    with pytest.raises(CustomControllerError, match="typo"):
        asyncio.run(reply_backend.set_controller({"mode": "custom", "code": code}))


def test_streaming_grippers_use_each_arms_geometry(reply_backend):
    backend = reply_backend
    backend.capabilities = FakeFR3Device(dual_arm=True).get_capabilities()
    for side, limit in (("left", 0.060), ("right", 0.075)):
        backend.capabilities["arms"][side]["gripper_geometry"] = {"width_range_m": [0, limit]}
    backend._active_controller = {"mode": "custom"}
    backend._custom_policy = Mock()
    backend._custom_policy.evaluate_action.return_value = CustomAction(gripper_left="open", gripper_right="open")
    backend.nuc.update = Mock(return_value={"stopped": True, "result": {}})
    asyncio.run(backend._drive_active_segment(1, duration_s=1, custom_goal={}))
    backend.nuc.update.assert_called_once_with(
        1, {"stop": False, "gripper_left": 0.060, "gripper_right": 0.075}, sample_id=None,
    )


@pytest.mark.parametrize("mode", ["joint_pd", "ik_pd"])
@pytest.mark.parametrize("dual", [False, True])
def test_controller_hint_only_names_supported_inner_modes(mode, dual):
    caps = FakeFR3Device(dual_arm=dual).get_capabilities()
    caps["supports_dual_arm_pose_targets"] = dual
    caps["custom_inner_modes"] = [mode]
    hint = build_real_v3_tool_schemas(caps)["set_controller"]["properties"]["code"]["description"]
    assert [name for name in ("joint_pd", "ik_pd") if name in hint] == [mode]
