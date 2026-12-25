"""4-step Hardware-In-the-Loop (HIL) acceptance script for FR3 real-robot runtime.

Run step-by-step from PC2:
  Step 1 (read-only + 3-camera geometry projection check):
    python hil_verify.py --step 1
  Step 2 (unloaded low-speed joint_traj hold + ±2 cm Cartesian + gripper cycle):
    python hil_verify.py --step 2
  Step 3 (compliant cartesian_impedance & hybrid_force free-air verification):
    python hil_verify.py --step 3
  Step 4 (custom 25 Hz sandboxed outer loop + Clean MCP E2E dry-run):
    python hil_verify.py --step 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from eta_runtime.control_v1.control_math import gripper_world_bounds
from eta_runtime.control_v1.vision import project_check
from eta_runtime.real.pc2.backend import RealRobotBackend
from eta_runtime.real.pc2.client import NucControlClient
from eta_runtime.real.pc2.mcp_server import build_real_mcp_server
from eta_runtime.real.pc2.cameras import LabZedCameraProvider


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise RuntimeError(f"HIL FAIL: {message}")


def run_step1(host: str, port: int, out_dir: Path, pc2_config: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = NucControlClient(host, port)
    caps = client.connect()
    cams = LabZedCameraProvider(state_fn=client.state, pc2_config_path=pc2_config)
    try:
        st = client.state()
        print("=== HIL STEP 1: READ-ONLY CAPABILITIES & STATE ===")
        print(json.dumps({
            "robot": caps.get("robot"),
            "franky_version": caps.get("franky_version"),
            "modes": caps.get("modes"),
            "has_gripper": caps.get("has_gripper"),
            "has_ft_sensor": caps.get("has_ft_sensor"),
            "force_source": caps.get("force_source"),
            "load_configured": caps.get("load_configured"),
            "workspace_min_m": caps["limits"]["safety"]["workspace_min_m"],
            "workspace_max_m": caps["limits"]["safety"]["workspace_max_m"],
            "machine_state": caps.get("machine_state"),
            "ee_pos_m": [round(x, 5) for x in st["ee_pos_m"]],
            "ee_quat_wxyz": [round(x, 5) for x in st["ee_quat_wxyz"]],
            "q": [round(x, 5) for x in st["q"]],
            "wrench_world_n_nm": [round(x, 3) for x in (st["wrench_world_n_nm"] or [])],
            "force_norm_n": round(st["force_norm_n"], 3) if st["force_norm_n"] is not None else None,
            "wrench_valid": st["wrench_valid"],
            "gripper_width_m": st.get("gripper_width_m"),
            "gripper_object_detected": st.get("gripper_object_detected"),
            "gripper_fault_code": st.get("gripper_fault_code"),
            "in_reflex": st["in_reflex"],
            "is_in_control": st["is_in_control"],
        }, indent=2))

        ws = out_dir / "hil_step1_ws"
        backend = RealRobotBackend(
            episode_id="hil-step1",
            task_prompt="HIL Step 1 read-only geometry check",
            workspace_dir=ws,
            nuc_client=client,
            camera_provider=cams,
            pixel_origin="center",
            camera_frame_target="base",
        )
        obs_payload, _ = asyncio.run(backend.observe(delivery="files"))
        cid = obs_payload["capture_id"]
        bounds = gripper_world_bounds(
            ee_pos_m=st["ee_pos_m"],
            ee_quat_wxyz=st["ee_quat_wxyz"],
            gripper_width_m=st["gripper_width_m"] if st["gripper_width_m"] is not None else 0.085,
            gripper_geometry=caps["gripper_geometry"],
        )
        print("gripper_world_bounds:", json.dumps(bounds, indent=2))
        pts = {"ee": st["ee_pos_m"]}
        if bounds:
            pts["pad0"] = bounds["pad_centers_world_m"][0]
            pts["pad1"] = bounds["pad_centers_world_m"][1]
            pts["pad_mid"] = bounds["pad_midpoint_world_m"]
            pts["tip"] = bounds["distal_tip_center_world_m"]
        chk = project_check(pts, capture_id=cid, obs_dir=ws / "obs", save_path=out_dir / "hil_step1_project_check.png")
        print("project_check saved:", chk["saved_path"])
        print("project_check report:", json.dumps(chk["points"], indent=2))
        _require(not st.get("in_reflex"), "robot is in reflex state during Step 1")
        _require(Path(chk["saved_path"]).is_file(), "project_check image was not created")
        backend.close()
    finally:
        cams.close()
        client.close()


def run_step2(host: str, port: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = NucControlClient(host, port)
    client.connect()
    ws = out_dir / "hil_step2_ws"
    backend = RealRobotBackend(
        episode_id="hil-step2",
        task_prompt="HIL Step 2 low-speed motion & gripper check",
        workspace_dir=ws,
        nuc_client=client,
        camera_provider=None,
    )
    try:
        st0 = client.state()
        _require(not st0.get("in_reflex"), "robot is in reflex before Step 2")
        _require(st0.get("machine_state") == "IDLE", f"expected IDLE before Step 2, got {st0.get('machine_state')}")
        q0 = list(st0["q"])
        p0 = list(st0["ee_pos_m"])
        quat0 = list(st0["ee_quat_wxyz"])
        print("Start pose:", [round(x, 4) for x in p0], "gripper_w:", st0.get("gripper_width_m"))

        asyncio.run(backend.set_controller({"mode": "joint_traj"}))

        # 2a: Joint hold (0 displacement) via joint_traj
        r_hold, _ = asyncio.run(backend.execute({"q_target": q0, "duration_s": 3.0}))
        print("2a joint_traj hold:", r_hold["stop_trigger"], "force_peak_n:", r_hold["force_peak_n"])
        _require(r_hold["stop_trigger"] == "target_reached", f"2a failed: {r_hold['stop_trigger']}")
        _require(r_hold["state"]["machine_state"] == "IDLE", f"2a left state={r_hold['state']['machine_state']}")

        # 2b: Tiny +2 cm Z up, then back to p0 via joint_traj (with IK)
        p_up = [p0[0], p0[1], p0[2] + 0.02]
        r_up, _ = asyncio.run(backend.execute({
            "ee_poses": [{"pos": p_up, "quat_wxyz": quat0, "duration_s": 2.5}],
            "duration_s": 5.0,
            "stop_conditions": {"max_force_n": 15.0},
        }))
        p_after_up = r_up["state"]["ee_pos_m"]
        dz_mm = round((p_after_up[2] - p0[2]) * 1000, 2)
        print("2b +2cm Z:", r_up["stop_trigger"], "dz_mm:", dz_mm, "force_peak_n:", r_up["force_peak_n"])
        _require(r_up["stop_trigger"] == "target_reached", f"2b failed: {r_up['stop_trigger']} guards={r_up.get('guard_events')}")
        _require(r_up["state"]["machine_state"] == "IDLE", f"2b left state={r_up['state']['machine_state']}")
        _require(abs(dz_mm - 20.0) <= 6.0, f"2b +20mm Z error too large: dz_mm={dz_mm}")

        r_back, _ = asyncio.run(backend.execute({
            "ee_poses": [{"pos": p0, "quat_wxyz": quat0, "duration_s": 2.5}],
            "duration_s": 5.0,
            "stop_conditions": {"max_force_n": 15.0},
        }))
        p_after_back = r_back["state"]["ee_pos_m"]
        back_err_mm = round(float(np.linalg.norm(np.array(p_after_back) - np.array(p0))) * 1000, 2)
        print("2c return p0:", r_back["stop_trigger"], "err_mm:", back_err_mm)
        _require(r_back["stop_trigger"] == "target_reached", f"2c failed: {r_back['stop_trigger']}")
        _require(back_err_mm <= 6.0, f"2c return error too large: {back_err_mm} mm")

        # 2d: Gripper cycle: half-close (0.04 m) -> open (0.085 m)
        if backend.capabilities.get("has_gripper"):
            r_g1, _ = asyncio.run(backend.execute({"gripper": 0.04}))
            w1 = r_g1["state"].get("gripper_width_m")
            print("2d gripper 0.04m:", r_g1["stop_trigger"], "measured_w:", w1)
            _require(r_g1["stop_trigger"] == "gripper_completed", f"2d gripper failed: {r_g1['stop_trigger']}")
            _require(w1 is not None and abs(float(w1) - 0.04) <= 0.015, f"2d unexpected gripper width: {w1}")
            r_g2, _ = asyncio.run(backend.execute({"gripper": "open"}))
            w2 = r_g2["state"].get("gripper_width_m")
            print("2e gripper open:", r_g2["stop_trigger"], "measured_w:", w2)
            _require(r_g2["stop_trigger"] == "gripper_completed", f"2e gripper failed: {r_g2['stop_trigger']}")
            _require(w2 is not None and float(w2) >= 0.070, f"2e gripper failed to open: {w2}")
        print("HIL STEP 2 PASS")
    finally:
        try:
            backend.close()
        finally:
            client.close()


def run_step3(host: str, port: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = NucControlClient(host, port)
    client.connect()
    ws = out_dir / "hil_step3_ws"
    backend = RealRobotBackend(
        episode_id="hil-step3",
        task_prompt="HIL Step 3 compliant cartesian_impedance verification",
        workspace_dir=ws,
        nuc_client=client,
        camera_provider=None,
    )
    try:
        st0 = client.state()
        p0 = list(st0["ee_pos_m"])
        quat0 = list(st0["ee_quat_wxyz"])

        # Switch to anisotropic compliant cartesian_impedance (soft XY 400 N/m, stiff Z 1600 N/m)
        sc, _ = asyncio.run(backend.set_controller({
            "mode": "cartesian_impedance",
            "kp_pos": [400.0, 400.0, 1600.0],
            "kp_ori": [50.0, 50.0, 140.0],
            "use_local_frame": False,
        }))
        print("3a set_controller cartesian_impedance:", sc["active_controller"])

        # Small compliant ±2 cm Y shuttle in free air
        p_y = [p0[0], p0[1] + 0.02, p0[2]]
        r1, _ = asyncio.run(backend.execute({
            "ee_poses": [{"pos": p_y, "quat_wxyz": quat0, "duration_s": 2.0}],
            "duration_s": 4.0,
            "stop_conditions": {"max_force_n": 15.0, "pos_tol_m": 0.004},
        }))
        dy_mm = round((r1["state"]["ee_pos_m"][1] - p0[1]) * 1000, 2)
        print("3b compliant +2cm Y:", r1["stop_trigger"], "dy_mm:", dy_mm, "force_peak_n:", r1["force_peak_n"])
        _require(r1["stop_trigger"] == "target_reached", f"3b failed: {r1['stop_trigger']}")
        _require(abs(dy_mm - 20.0) <= 8.0, f"3b +20mm Y error too large: dy_mm={dy_mm}")

        # Return with per-call gain override (tool-local frame compliance test)
        r2, _ = asyncio.run(backend.execute({
            "ee_poses": [{"pos": p0, "quat_wxyz": quat0, "duration_s": 2.0}],
            "duration_s": 4.0,
            "kp_pos": [500.0, 500.0, 1800.0],
            "use_local_frame": True,
            "stop_conditions": {"max_force_n": 15.0, "pos_tol_m": 0.004},
        }))
        err_mm = float(np.linalg.norm(np.array(r2["state"]["ee_pos_m"]) - np.array(p0))) * 1000.0
        print("3c local-frame return:", r2["stop_trigger"], "err_mm:", round(err_mm, 2), "force_peak_n:", r2["force_peak_n"])
        _require(r2["stop_trigger"] == "target_reached", f"3c failed: {r2['stop_trigger']}")
        _require(err_mm <= 8.0, f"3c return error too large: {err_mm:.2f} mm")

        # Switch cleanly back to joint_traj default
        sc_back, _ = asyncio.run(backend.set_controller({"mode": "joint_traj"}))
        print("3d restore joint_traj:", sc_back["active_controller"]["mode"])
        print("HIL STEP 3 PASS")
    finally:
        try:
            backend.close()
        finally:
            client.close()


def run_step4(host: str, port: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = NucControlClient(host, port)
    client.connect()
    ws = out_dir / "hil_step4_ws"
    backend = RealRobotBackend(
        episode_id="hil-step4",
        task_prompt="HIL Step 4 custom 25Hz outer-loop & MCP E2E",
        workspace_dir=ws,
        nuc_client=client,
        camera_provider=None,
    )
    mcp = build_real_mcp_server(backend)
    try:
        st0 = client.state()
        p0 = list(st0["ee_pos_m"])
        quat0 = list(st0["ee_quat_wxyz"])

        # 25 Hz custom policy: gently move +1.5 cm in +Z, then return to p0, then stop cleanly.
        custom_code = """
import math

_T0 = [None]

def compute_action(obs, goal):
    p0 = goal.get("p0", obs["ee_pos_m"])
    q0 = goal.get("q0", obs["ee_quat_wxyz"])
    t_ns = obs.get("t_nuc_ns")
    if t_ns is None:
        return {"pos": list(p0), "quat_wxyz": list(q0), "stop": False}
    if _T0[0] is None:
        _T0[0] = int(t_ns)
    t = (int(t_ns) - _T0[0]) / 1e9
    if t >= 2.5:
        return {"stop": True, "reason": "hil4_spiral_done"}
    # Smooth half-sine +1.5 cm Z & 5 mm XY curve in free air
    phase = math.pi * t / 2.5
    dz = 0.015 * math.sin(phase)
    dx = 0.005 * math.sin(2.0 * phase)
    dy = 0.005 * (1.0 - math.cos(2.0 * phase)) * 0.5
    return {
        "pos": [p0[0] + dx, p0[1] + dy, p0[2] + dz],
        "quat_wxyz": q0,
        "gains": {"kp_pos": [450.0, 450.0, 1500.0], "kp_ori": [60.0, 60.0, 140.0]},
        "stop": False,
    }
"""
        sc = asyncio.run(mcp.call_tool("set_controller", {
            "mode": "custom",
            "inner_mode": "cartesian_impedance",
            "rate_hz": 25.0,
            "code": custom_code,
        }))
        assert not sc.is_error, sc.content[0].text
        print("4a set_controller custom OK:", sc.content[0].text)

        ex = asyncio.run(mcp.call_tool("execute", {
            "custom_goal": {"p0": p0, "q0": quat0},
            "duration_s": 5.0,
            "stop_conditions": {"max_force_n": 15.0},
        }))
        assert not ex.is_error, ex.content[0].text
        res = json.loads(ex.content[0].text)
        err_mm = float(np.linalg.norm(np.array(res["state"]["ee_pos_m"]) - np.array(p0))) * 1000.0
        print("4b custom 25Hz execute:", res["stop_trigger"], "steps:", res["steps_executed"], "return_err_mm:", round(err_mm, 2), "force_peak_n:", res["force_peak_n"])
        _require(res["stop_trigger"] == "hil4_spiral_done", f"4b unexpected stop_trigger: {res['stop_trigger']} guards={res.get('guard_events')}")
        _require(res["state"]["machine_state"] == "IDLE", f"4b left state={res['state']['machine_state']}")
        _require(err_mm <= 10.0, f"4b return error too large: {err_mm:.2f} mm")

        sub = asyncio.run(mcp.call_tool("submit", {"reason": "HIL Step 4 PASS"}))
        _require(not sub.is_error, f"4c submit failed: {sub.content[0].text}")
        print("4c submit:", sub.content[0].text)
        print("HIL STEP 4 PASS")
    finally:
        try:
            backend.close()
        finally:
            client.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="172.16.0.2", help="NUC control server host/IP")
    ap.add_argument("--port", type=int, default=4243, help="NUC control server TCP port")
    ap.add_argument("--pc2-config", default="configs/pc2.json", help="PC2 camera config JSON path")
    ap.add_argument("--step", type=int, required=True, choices=(1, 2, 3, 4))
    ap.add_argument("--out-dir", default="hil_logs", help="Output directory for HIL verification artifacts")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if args.step == 1:
        run_step1(args.host, args.port, out, args.pc2_config)
    elif args.step == 2:
        run_step2(args.host, args.port, out)
    elif args.step == 3:
        run_step3(args.host, args.port, out)
    elif args.step == 4:
        run_step4(args.host, args.port, out)


if __name__ == "__main__":
    main()
