"""Comprehensive 6-point hardware & controller audit for FR3 real-robot runtime."""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from PIL import Image

from eta_runtime.control_v1.control_math import (
    gripper_world_bounds,
    orientation_error_world,
    quat_wxyz_to_rot,
)
from eta_runtime.control_v1.vision import load_all, project_check
from eta_runtime.real.pc2.backend import RealRobotBackend
from eta_runtime.real.pc2.cameras import LabZedCameraProvider
from eta_runtime.real.pc2.client import NucControlClient


def main() -> None:
    ap = argparse.ArgumentParser(description="6-point hardware and controller audit for FR3 real-robot runtime")
    ap.add_argument("--host", default="172.16.0.2", help="NUC control server host/IP")
    ap.add_argument("--port", type=int, default=4243, help="NUC control server TCP port")
    ap.add_argument("--pc2-config", default="configs/pc2.json", help="PC2 camera config JSON path")
    ap.add_argument("--mode", default="auto", choices=("auto", "cartesian_impedance", "osc"), help="Controller mode to audit (auto prefers cartesian_impedance when osc is disabled)")
    args = ap.parse_args()

    c = NucControlClient(args.host, args.port)
    caps = c.connect()
    modes = set(caps.get("modes") or ())
    if args.mode == "auto":
        mode = "cartesian_impedance" if "cartesian_impedance" in modes else ("osc" if "osc" in modes else str(caps.get("default_mode", "cartesian_impedance")))
    else:
        mode = args.mode
    if mode not in modes:
        raise RuntimeError(f"Requested mode {mode!r} is disabled on NUC (enabled={sorted(modes)})")
    if mode == "osc":
        c.configure({"mode": "osc", "kp_pos": [500.0, 500.0, 500.0], "kp_ori": [300.0, 300.0, 300.0], "k_null": 5.0})
    else:
        c.configure({"mode": "cartesian_impedance", "kp_pos": [2200.0, 2200.0, 2200.0], "kp_ori": [160.0, 160.0, 80.0], "k_null": 2.0})

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        b = RealRobotBackend(episode_id="audit", task_prompt="audit", workspace_dir=tdp, nuc_client=c)

        # Test A: 32 cm real-workspace transit under OSC to [0.65, 0.05, 0.25] downward
        q_down = [0.0, -0.92388, -0.382683, 0.0]
        p_work = [0.65, 0.05, 0.25]
        r1, _ = asyncio.run(b.execute({
            "ee_poses": [{"pos": p_work, "quat_wxyz": q_down, "duration_s": 3.5}],
            "duration_s": 5.5,
            "stop_conditions": {"max_force_n": 20.0, "pos_tol_m": 0.005, "ori_tol_rad": 0.06},
        }))
        p_got = np.array(r1["state"]["ee_pos_m"])
        pos_err_mm = float(np.linalg.norm(p_got - np.array(p_work))) * 1000.0
        ori_err_deg = float(np.degrees(np.linalg.norm(
            orientation_error_world(quat_wxyz_to_rot(r1["state"]["ee_quat_wxyz"]), quat_wxyz_to_rot(q_down))
        )))
        print(
            "[A] OSC far-reach [0.65,0.05,0.25]:",
            "trig=", r1["stop_trigger"],
            f"pos_err={pos_err_mm:.2f}mm",
            f"ori_err={ori_err_deg:.2f}deg",
            f"Fmax={r1['force_peak_n']:.2f}N",
            f"Fnow={r1['state']['force_norm_n']:.2f}N",
            "state=", r1["state"]["machine_state"],
        )

        # Test B: Controlled user_force_guard trigger in OSC (mid-air, zero collision!) -> must NOT latch FAULT!
        f_now = float(r1["state"]["force_norm_n"])
        f_lim = max(0.8, round(f_now - 0.5, 2))
        r2, _ = asyncio.run(b.execute({
            "ee_poses": [{"pos": [0.65, 0.05, 0.24], "quat_wxyz": q_down, "duration_s": 1.5}],
            "duration_s": 3.0,
            "stop_conditions": {"max_force_n": f_lim},
        }))
        print(
            f"[B] OSC user_force_guard (lim={f_lim}N):",
            "trig=", r2["stop_trigger"],
            "state=", r2["state"]["machine_state"],
            "reflex=", r2["state"]["in_reflex"],
            "err=", r2.get("error"),
            "guards=", r2.get("guard_events"),
        )

        # Test C: Immediately execute another OSC move (+2 cm up) proving machine_state stayed IDLE!
        r3, _ = asyncio.run(b.execute({
            "ee_poses": [{"pos": [0.65, 0.05, 0.27], "quat_wxyz": q_down, "duration_s": 1.5}],
            "duration_s": 3.0,
            "stop_conditions": {"max_force_n": 20.0},
        }))
        print(
            "[C] OSC post-guard recovery move:",
            "trig=", r3["stop_trigger"],
            f"z={r3['state']['ee_pos_m'][2]:.4f}",
            "state=", r3["state"]["machine_state"],
        )

        # Test D: q_target auto-fallback to joint_traj back to Home, verify active mode stays osc!
        r4, _ = asyncio.run(b.execute({
            "q_target": caps["q_home_rad"],
            "duration_s": 6.0,
            "gripper": "open",
        }))
        caps_after = c.get_capabilities()
        print(
            "[D] q_target Home fallback:",
            "trig=", r4["stop_trigger"],
            "ee=", [round(x, 4) for x in r4["state"]["ee_pos_m"]],
            "grip=", r4["state"]["gripper_width_m"],
            "active_mode=", caps_after["active_controller"]["mode"],
        )
        b.close()

    # Test E: 3-camera NEURAL capture, tabletop Z consistency, gripper projection & LED check
    cams = LabZedCameraProvider(state_fn=c.state, pc2_config_path=args.pc2_config)
    try:
        with tempfile.TemporaryDirectory() as td2:
            td2p = Path(td2)
            b2 = RealRobotBackend(
                episode_id="cam-audit",
                task_prompt="cam audit",
                workspace_dir=td2p,
                nuc_client=c,
                camera_provider=cams,
                pixel_origin="center",
                camera_frame_target="base",
            )
            obs_p, _ = asyncio.run(b2.observe(delivery="files"))
            cid = obs_p["capture_id"]
            frames = load_all(cid, obs_dir=td2p / "obs")
            for cname, fr in frames.items():
                pts = fr.points(step=4)
                m = (
                    (pts[:, 0] > 0.42) & (pts[:, 0] < 0.52)
                    & (pts[:, 1] > -0.22) & (pts[:, 1] < -0.10)
                    & (pts[:, 2] > -0.10) & (pts[:, 2] < -0.04)
                )
                z_med = float(np.median(pts[m, 2])) * 1000.0 if np.any(m) else float("nan")
                print(f"[E] {cname:9s}: shape={fr.rgb.shape} table_Z={z_med:.2f}mm (n={int(np.sum(m))})")
            st_now = c.state()
            bounds = gripper_world_bounds(
                ee_pos_m=st_now["ee_pos_m"],
                ee_quat_wxyz=st_now["ee_quat_wxyz"],
                gripper_width_m=st_now["gripper_width_m"],
                gripper_geometry=caps["gripper_geometry"],
            )
            project_check(
                {
                    "pad0": bounds["pad_centers_world_m"][0],
                    "pad1": bounds["pad_centers_world_m"][1],
                    "tip": bounds["distal_tip_center_world_m"],
                },
                capture_id=cid,
                obs_dir=td2p / "obs",
                save_path="/tmp/audit_3cam.png",
            )
            Image.fromarray(frames["auxiliary"].rgb).crop((480, 150, 780, 460)).save("/tmp/audit_led.png")
            print("[E] Saved /tmp/audit_3cam.png and /tmp/audit_led.png")
            b2.close()
    finally:
        cams.close()
        c.close()


if __name__ == "__main__":
    main()
