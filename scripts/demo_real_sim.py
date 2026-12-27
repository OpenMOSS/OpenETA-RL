#!/usr/bin/env python3
"""Run real over loopback with a headless MuJoCo FR3 arm."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from eta_runtime.control_v1.control_math import rot_to_quat_wxyz
from eta_runtime.landlock import stage_robot_sdk
from eta_runtime.real.nuc.engine import RealControlEngine
from eta_runtime.real.nuc.fr3 import (
    FR3_DEFAULT_LIMITS,
    FR3_JOINT_LIMITS_RAD,
    FR3_JOINT_NAMES,
    FR3_Q_HOME_RAD,
    FR3_TORQUE_LIMITS_NM,
)
from eta_runtime.real.nuc.server import NucControlServer
from eta_runtime.real.pc2.client import NucControlClient

MODES = ("joint_traj", "cartesian_impedance", "hybrid_force")


def fr3_mjcf() -> str:
    # FR3 joint frames and flange offset from MuJoCo Menagerie (Apache-2.0).
    # https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3
    frames = (
        ("0 0 .333", "1 0 0 0"), ("0 0 0", "1 -1 0 0"),
        ("0 -.316 0", "1 1 0 0"), (".0825 0 0", "1 1 0 0"),
        ("-.0825 .384 0", "1 -1 0 0"), ("0 0 0", "1 1 0 0"),
        (".088 0 0", "1 1 0 0"),
    )
    bodies = []
    for name, (lo, hi), (pos, quat) in zip(FR3_JOINT_NAMES, FR3_JOINT_LIMITS_RAD, frames, strict=True):
        bodies.append(f'<body pos="{pos}" quat="{quat}">'
                      f'<joint name="{name}" range="{lo} {hi}" damping="2" armature=".1"/>'
                      '<inertial pos="0 0 0" mass="1" diaginertia=".02 .02 .02"/>')
    return f"""<mujoco model="FR3 demo">
      <compiler angle="radian"/>
      <option timestep=".002" integrator="implicitfast"/>
      <worldbody>
        <geom name="table" type="plane" pos="0 0 .577" size="1 1 .1"/>
        {''.join(bodies)}
        <site name="tcp" pos="0 0 .107"/>
        <geom name="tip" type="sphere" pos="0 0 .107" size=".012" mass=".02"/>
        {'</body>' * len(bodies)}
      </worldbody>
    </mujoco>"""


class SimFR3:
    """Minimal device adapter with approximate inertia and a contact sphere at the flange."""

    def __init__(self):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(fr3_mjcf())
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = FR3_Q_HOME_RAD
        mujoco.mj_forward(self.model, self.data)
        self.tcp = self.data.site("tcp")
        self.target_q = None
        self.cartesian = False
        self.next_step = time.monotonic()

    def get_capabilities(self):
        return {
            "robot": "Franka Research 3 (MuJoCo)", "backend": "mujoco", "arm_dof": 7,
            "joint_names": list(FR3_JOINT_NAMES), "joint_limits_rad": [list(limit) for limit in FR3_JOINT_LIMITS_RAD],
            "world_frame": "franka_base", "base_to_world": np.eye(4).tolist(), "limits": FR3_DEFAULT_LIMITS,
            "default_mode": MODES[0], "modes": list(MODES), "has_gripper": False, "has_ft_sensor": True,
            "force_source": "mujoco_contact",
        }

    def start_joint_waypoints(self, waypoints, **_):
        self.target_q = np.asarray(waypoints[-1])
        self.next_step = time.monotonic()

    def start_cartesian_tracker(self, *, kp_pos, kp_ori, damping, **_):
        self.cartesian = True
        self.stiffness = np.asarray([*kp_pos, *kp_ori])
        self.damping = np.asarray(damping) if damping is not None else 2 * np.sqrt(self.stiffness)
        self.update_cartesian_target(self.tcp.xpos, rot_to_quat_wxyz(self.tcp.xmat.reshape(3, 3)))
        self.next_step = time.monotonic()

    def update_cartesian_target(self, pos, quat_wxyz, *, wrench_world_ff=None):
        self.target_pos = np.array(pos)
        self.target_quat = np.array(quat_wxyz)
        self.feedforward = np.zeros(6) if wrench_world_ff is None else np.asarray(wrench_world_ff)

    def _step(self):
        if self.cartesian:
            rotation = self.tcp.xmat.reshape(3, 3)
            angular_error = np.zeros(3)
            self.mj.mju_subQuat(angular_error, self.target_quat, rot_to_quat_wxyz(rotation))
            error = np.r_[self.target_pos - self.tcp.xpos, rotation @ angular_error]
            jacobian = np.zeros((6, 7))
            self.mj.mj_jacSite(self.model, self.data, jacobian[:3], jacobian[3:], self.tcp.id)
            wrench = self.stiffness * error - self.damping * (jacobian @ self.data.qvel) + self.feedforward
            torque = jacobian.T @ wrench
        else:
            torque = 100 * (self.target_q - self.data.qpos) - 16 * self.data.qvel
        limits = np.asarray(FR3_TORQUE_LIMITS_NM)
        self.data.qfrc_applied[:] = np.clip(torque + self.data.qfrc_bias, -limits, limits)
        self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)

    def read_state(self):
        now = time.monotonic()
        dt = self.model.opt.timestep
        if self.cartesian or self.target_q is not None:
            steps = min(25, max(0, int((now - self.next_step) / dt)))
            for _ in range(steps):
                self._step()
            self.next_step = max(self.next_step + steps * dt, now - 25 * dt)
        wrench = np.zeros(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            force = np.zeros(6)
            self.mj.mj_contactForce(self.model, self.data, index, force)
            # The plane is geom1 and the tip is geom2 in this two-geom model.
            wrench[:3] += contact.frame.reshape(3, 3).T @ force[:3]
        tracking = self.target_q is not None and (
            np.max(np.abs(self.target_q - self.data.qpos)) > 0.001 or np.max(np.abs(self.data.qvel)) > 0.01
        )
        return {
            "q": self.data.qpos.tolist(), "dq": self.data.qvel.tolist(), "ee_pos_m": self.tcp.xpos.tolist(),
            "ee_quat_wxyz": rot_to_quat_wxyz(self.tcp.xmat.reshape(3, 3)).tolist(),
            "wrench_world_n_nm": wrench.tolist(), "wrench_valid": True,
            "force_norm_n": float(np.linalg.norm(wrench[:3])), "is_in_control": bool(self.cartesian or tracking),
        }

    def stop_graceful(self):
        self.target_q = None
        self.cartesian = False
        self.data.qvel[:] = 0
        return {"stopped": True}


async def run_demo(workspace: Path, *, smoke_test: bool) -> list[dict]:
    from eta_runtime.real.pc2.backend import RealRobotBackend

    sdk_path = stage_robot_sdk(stage_parent=workspace)
    sys.path.insert(0, str(sdk_path.parent))
    try:
        import robot_sdk as sdk
    finally:
        sys.path.pop(0)

    engine = RealControlEngine(SimFR3(), armed=True)
    server = NucControlServer(engine, host="127.0.0.1", port=0, supervision_hz=100.0, state_push_hz=50.0)
    with closing(server), closing(NucControlClient(*server.start())) as client:
        client.connect()
        with closing(RealRobotBackend(
            episode_id="fr3-sim", task_prompt="Move the simulated arm and make light table contact.",
            workspace_dir=workspace, nuc_client=client,
        )) as backend:
            reports = []
            for mode in MODES:
                state = sdk.read_latest_state(workspace / "obs/state.json")["state"]
                controller = {"mode": mode}
                goal = {"duration_s": 0.8 if smoke_test else 1.5}
                if mode == "joint_traj":
                    target = list(state["q"])
                    target[0] += 0.035
                    goal["q_target"] = target
                elif mode == "cartesian_impedance":
                    pos = list(state["ee_pos_m"])
                    pos[1] += 0.012
                    goal["ee_poses"] = [{"pos": pos, "quat_wxyz": state["ee_quat_wxyz"]}]
                else:
                    controller.update(force_axis="-z", force_target_n=2.0)

                await backend.set_controller(controller)
                result, _ = await backend.execute(goal)
                trace = sdk.read_segment(result["segment"], metadata_path=workspace / "obs/episode_metadata.json")
                segment = json.loads(trace["summary_json"].item())
                if segment["stop_trigger"] not in ("target_reached", "segment_timeout") or "q" not in trace:
                    raise RuntimeError(f"{mode} stopped with {segment['stop_trigger']}: {result['state'].get('fault')}")
                reports.append({
                    "mode": segment["mode"], "stop": segment["stop_trigger"], "samples": len(trace["q"]),
                    "joint_motion_rad": float(np.linalg.norm(trace["q"][-1] - state["q"])),
                    "tcp_motion_m": float(np.linalg.norm(trace["ee_pos"][-1] - state["ee_pos_m"])),
                    "force_peak_n": segment["force_peak_n"],
                })
            await backend.submit(reason="Simulation complete")
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Use shorter controller segments.")
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = "disable"
    with tempfile.TemporaryDirectory(prefix="eta-fr3-sim-") as workspace:
        print(json.dumps(asyncio.run(run_demo(Path(workspace), smoke_test=args.smoke_test)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
