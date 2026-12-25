"""Stock Pi harness runner for closed-loop agentic robot control (v1).

Launches ``pi -p --mode json`` against an in-process Streamable HTTP MCP v1 server
with BOTH Pi's built-in coding tools (``read,bash,edit,write``) AND the 4 MCP robot
tools (``mcp__eta_control__*``), pointed at a clean per-episode workspace containing
ONLY the robot-only MJCF (``robot/panda_wiper.xml``), static spec/calibration
(``robot/robot_spec.json``), and on-demand RGB-D/trace files (``.eta-obs/``).
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import SCHEMA_VERSION
from .backend import ControlV1Backend
from .mcp_server import running_control_v1_http_server
from .schemas import (
    MAX_FORCE_RETREAT_GRACE,
    MAX_SEGMENT_DURATION_S,
    MIN_SEGMENT_DURATION_S,
    schema_hash,
)
from .wipe_env import WIPE_MARKER_RULE

MCP_SERVER_KEY = "eta_control"
DEFAULT_QWEN_MODEL = os.environ.get("ETA_LLM_MODEL", "Qwen3.8-27B")
MCP_TIMEOUT_S = 600.0
REQUIRED_PYTHON_MODULES = ("mujoco", "numpy", "scipy", "PIL")


def resolve_venv_python(python_bin: str | None = None) -> str:
    """Return an absolute path to the venv Python WITHOUT following symlinks to bare CPython."""
    raw = python_bin or sys.executable
    if os.sep not in raw and (os.altsep is None or os.altsep not in raw):
        found = shutil.which(raw)
        if found:
            return os.path.abspath(found)
    return os.path.abspath(raw)


def verify_python_interpreter(python_bin: str, *, env: dict[str, str] | None = None) -> None:
    """Deterministic preflight: confirm declared Python and `python3` on PATH import required packages."""
    check_code = "import " + ", ".join(REQUIRED_PYTHON_MODULES) + "; print('ok')"
    for label, exe in (("declared python_bin", python_bin), ("PATH python3", "python3")):
        try:
            proc = subprocess.run(
                [exe, "-c", check_code],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except OSError as exc:
            raise RuntimeError(f"Preflight failed for {label} ({exe!r}): {exc}") from exc
        if proc.returncode != 0 or "ok" not in proc.stdout:
            raise RuntimeError(
                f"Preflight failed for {label} ({exe!r}): rc={proc.returncode} "
                f"stderr={proc.stderr.strip()[:400]}"
            )


def detect_curobo_available(python_bin: str, *, env: dict[str, str] | None = None) -> bool:
    """Return True if the supported cuRobo planner and CUDA are available from ``python_bin``."""
    try:
        proc = subprocess.run(
            [python_bin, "-c", "import torch; from curobo.motion_planner import MotionPlanner; "
             "assert torch.cuda.is_available(); print('curobo_ok')"],
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return proc.returncode == 0 and "curobo_ok" in proc.stdout
    except OSError:
        return False


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def build_agent_system_prompt(
    *,
    python_bin: str,
    profile: str,
    timeout_s: float,
    has_curobo: bool = False,
    curobo_interface: Literal["mcp", "lib"] = "mcp",
    has_gripper: bool = False,
    base_pos: list[float] | None = None,
    camera_names: tuple[str, ...] | list[str] = ("frontview", "sideview"),
    robot_workspace_rel: dict[str, str] | None = None,
    robot_name: str = "Franka Panda",
    arm_dof: int = 7,
    image_width: int = 320,
    image_height: int = 240,
    control_hz: float = 100.0,
    can_set_controller: bool | None = None,
    supports_direct_torque: bool = True,
    dual_arm: bool = False,
    gripper_width_range_m: tuple[float, float] | list[float] | None = None,
    torque_limits_nm: list[float] | None = None,
    base_to_world: list[list[float]] | np.ndarray | None = None,
    supported_control_modes: list[str] | tuple[str, ...] | None = None,
    variant_family: str | None = None,
    is_wiper: bool | None = None,
    has_ft_sensor: bool | None = None,
    gripper_mode: str | None = None,
    tool_frame: str | None = None,
    downward_quat_presets: dict[str, Any] | None = None,
    dual_arm_bases: dict[str, Any] | None = None,
    camera_frames: dict[str, dict[str, Any]] | None = None,
    supports_ee_pose_targets: bool | None = None,
    supports_joint_targets: bool | None = None,
    tool_contract: Literal["v1", "legacy_pilot", "clean"] = "clean",
    has_robot_sdk: bool = False,
    kernel_sandbox: bool = False,
    has_success_criteria: bool = False,
    has_gripper_world_bounds: bool | None = None,
) -> str:
    if tool_contract == "clean":
        cameras = ", ".join(camera_names)
        gripper_args = "sdk.read_latest_state(), arm=..." if dual_arm else "sdk.read_latest_state()"
        arm_key = "'left'|'right'" if dual_arm else "'arm'"
        lines = [
            "You control a persistent robot simulation using MCP and workspace Python.",
            "Read the task in `obs/episode_metadata.json` and the robot contract in `robot/robot_spec.json`.",
            f"Use `{python_bin}` for local Python (write scratch under `./` or `$TMPDIR`, not `/tmp`). Episode wall-clock budget is {timeout_s:g} s.",
            f"Cameras: {cameras}. Use `observe()` for RGB-D, `delivery='state'` for proprioception.",
            "Use `execute` for bounded motion and `submit` when done.",
            (
                "In workspace Python, `import robot_sdk as sdk`: "
                "`sdk.read_latest_state()` returns `{'state', 'active_controller', 'episode_safety'}` from `obs/state.json`; "
                "`sdk.read_segment(segment)` loads immutable segment telemetry (1-indexed); "
                f"`u = sdk.unproject_capture(capture_id, camera, coords)` (`normalized=False` for pixels) returns dict with `u['world_pos_m'][u['valid']]` and `u['base_to_world'][{arm_key}]` for `sdk.world_to_base(xyz, mat)`."
                + (
                    f" `sdk.gripper_world_bounds({gripper_args})` computes CAD gripper geometry."
                    if has_gripper_world_bounds is not False
                    else ""
                )
                + " Advanced math primitives live in `robot_sdk.control_math`."
            ),
        ]
        if can_set_controller or (
            can_set_controller is None and profile in ("full", "controller_only")
            and (supports_direct_torque or supports_joint_targets is not False)
        ):
            lines.append("Use `set_controller` to configure control or install a custom policy via `robot_sdk/`.")
        if has_curobo:
            lines.append(
                "Use `curobo.motion_planner` and `curobo.inverse_kinematics` with robot-base-frame poses and obstacles."
                if curobo_interface == "lib" else
                "Use `curobo_plan_motion` or `curobo_solve_ik` for planning."
            )
        if has_success_criteria:
            lines.append("Read `robot/success_criteria.json` for the public acceptance criteria.")
        return "\n\n".join(lines)

    from .controllers import downward_presets_from_base_to_world

    pilot = tool_contract == "legacy_pilot"
    point_call = "observe(capture_id=..., point_queries=...)" if pilot else "observe(point_queries=...)"

    rn_low = str(robot_name or "").lower()
    if is_wiper is not None:
        _is_wiper = bool(is_wiper)
    elif variant_family is not None:
        _is_wiper = variant_family in ("panda_obstacle_wipe_v1", "panda_wipe_contact_v1")
    else:
        _is_wiper = (not has_gripper) and supports_direct_torque and ("stick" not in rn_low)

    if has_ft_sensor is not None:
        _has_ft_sensor = bool(has_ft_sensor)
    else:
        _has_ft_sensor = bool(supports_direct_torque and ("vlabench" not in rn_low))

    if gripper_mode is not None:
        _gripper_mode = str(gripper_mode)
    elif any(k in rn_low for k in ("longerfingergripper", "calvin", "google robot", "widowx-250")):
        _gripper_mode = "binary"
    else:
        _gripper_mode = "continuous"

    if base_to_world is not None:
        T_bw = np.asarray(base_to_world, dtype=np.float64).reshape(4, 4)
        base_xyz = [round(float(v), 4) for v in T_bw[:3, 3]]
        is_identity_rot = bool(np.allclose(T_bw[:3, :3], np.eye(3), atol=1e-4))
    else:
        T_bw = np.eye(4, dtype=np.float64)
        base_xyz = [round(float(v), 4) for v in (base_pos or [-0.41, 0.0, 0.912])]
        T_bw[:3, 3] = base_xyz
        is_identity_rot = True

    if robot_workspace_rel is not None:
        rel = dict(robot_workspace_rel)
    else:
        rel = {
            "mjcf_path": (
                "robot/panda_wiper.xml"
                if _is_wiper
                else ("robot/panda_gripper.xml" if supports_direct_torque else None)
            ),
            "spec_path": "robot/robot_spec.json",
            "curobo_yml_path": (
                "robot/panda_wiper_curobo.yml"
                if _is_wiper
                else ("robot/panda_gripper_curobo.yml" if has_gripper else None)
            ),
        }
    mjcf_rel = rel.get("mjcf_path")
    spec_rel = rel.get("spec_path", "robot/robot_spec.json")
    curobo_yml_rel = rel.get("curobo_yml_path") or (
        "robot/panda_wiper_curobo.yml" if _is_wiper else "robot/panda_gripper_curobo.yml"
    )
    resolved_tool_frame = (
        str(tool_frame)
        if tool_frame
        else ("wiper_tip" if _is_wiper else ("grip_site" if supports_direct_torque else "ee_link"))
    )
    cam_list_str = ", ".join(f"`{c}`" for c in camera_names)
    dt_s = 1.0 / control_hz if control_hz > 0 else 0.01

    # Infer supported execute target modes truthfully from supported_control_modes if not passed explicitly.
    modes_list = [str(m).lower() for m in (supported_control_modes or ())]
    if supports_ee_pose_targets is None:
        if supports_direct_torque or not modes_list:
            _supports_ee = True
        else:
            _supports_ee = any(("ee" in m or "pose" in m) for m in modes_list)
    else:
        _supports_ee = bool(supports_ee_pose_targets)
    if supports_joint_targets is None:
        if supports_direct_torque or not modes_list:
            _supports_joint = True
        else:
            _supports_joint = any("joint" in m for m in modes_list)
    else:
        _supports_joint = bool(supports_joint_targets)

    can_ctrl = (
        (profile in ("full", "controller_only") and (supports_direct_torque or _supports_joint))
        if can_set_controller is None
        else bool(can_set_controller)
    )

    if can_ctrl and supports_direct_torque:
        math_hint = "; `robot_sdk/control_math.py` is importable via `import control_math`" if has_robot_sdk else ""
        ctrl_line = (
            f"- `set_controller`: switch/tune the {control_hz:g} Hz torque controller (`osc`, `ik_pd`, `joint_pd`, or "
            "`custom`/`custom_torque` defining `compute_action(obs, goal)` or `compute_torque(obs, goal)` via inline `code` "
            f"or workspace `code_path`{math_hint}) WITHOUT advancing simulation time.\n"
        )
    elif can_ctrl:
        ctrl_line = (
            f"- `set_controller`: optionally install a custom {control_hz:g} Hz closed-loop policy (`mode=\"custom\"` defining "
            "`compute_action(obs, goal)` returning joint/pose/gripper targets or `stop=True`, via inline `code` or workspace "
            "`code_path`; restore built-in tracking with `mode=\"default\"`) WITHOUT advancing simulation time.\n"
        )
    elif supports_direct_torque:
        ctrl_line = f"- `set_controller` is disabled in ablation profile `{profile}`; you operate with the fixed default controller.\n"
    else:
        ctrl_line = (
            f"- `set_controller` is not available on this kinematic/PD backend (control modes: "
            f"`{list(supported_control_modes) if supported_control_modes else ['kinematic_ee_pose']}`, see `{spec_rel}`); "
            "send targets directly via `execute`.\n"
        )
    curobo_section = ""
    if has_curobo and curobo_interface == "lib":
        exec_wp_path_hint = (
            '`execute(episode_id=..., dual_arm={"arm": "left"|"right"}, q_waypoints_path="plan.npy")` (6-DoF) or `execute(episode_id=..., q_waypoints_path="plan.npy")` (12-DoF)'
            if dual_arm
            else '`execute(episode_id=..., q_waypoints_path="plan.npy")`'
        )
        base_frame_clause = (
            "transform world coords via `control_math.world_to_base(world_xyz, base_to_world)` using the capture manifest's `base_to_world`"
            if pilot
            else (
                f"transform world coords via `base_to_world`, or use "
                f"{'`left_base_pos_m` / `right_base_pos_m`' if dual_arm else '`base_pos_m`'} from `{point_call}`"
            )
        )
        dual_curobo_line = ""
        if dual_arm:
            left_yml = rel.get("curobo_left_yml_path") or curobo_yml_rel
            right_yml = rel.get("curobo_right_yml_path") or curobo_yml_rel
            dual_curobo_line = (
                f"- **Dual-arm 6-DoF configs**: `left`: `{left_yml}` (`fl_tcp`, `state[\"arms\"][\"left\"][\"q\"]`); "
                f"`right`: `{right_yml}` (`fr_tcp`, `state[\"arms\"][\"right\"][\"q\"]`).\n"
            )
        sdk_curobo_note = " (`robot_sdk/_runtime/curobo_bridge.py`)" if has_robot_sdk else ""
        curobo_section = f"""
### GPU Collision-Aware Planning (`import curobo` 0.9.0)
- `import curobo` (host GPU planner{sdk_curobo_note}) uses robot-only `{curobo_yml_rel}` (`tool_frames: ["{resolved_tool_frame}"]`, **zero scene objects/obstacles**).
{dual_curobo_line}- **Base-frame contract**: target poses & `Scene` obstacles are in **robot base frame** ({base_frame_clause}). Checks cover self-collision + supplied `Scene` geometry (`sphere + capsule <= 16`, `Capsule` shares sphere limit, `cylinder <= 16`, `cuboid <= 128`, `<= 128 total`).
- Seeded host GPU solves return CPU NumPy arrays (`q_batch <= 2048` for FK/collision). Inspect installed `curobo` modules on demand for cfg options, `kin.get_joint_limits()`, `kin.compute_kinematics(js).robot_spheres`, and `planner.ik_solver.solve_pose(...)` (batch=1).
- Save sparse `.npy` (`<=64` rows over `duration_s`) or tick-native `.npz` (`1–3000` rows, `dt_s`/`timestamps_s` or 1 row/tick capped by `duration_s`, optional `gripper`/`gripper_left`/`gripper_right`) and pass via {exec_wp_path_hint} (`res.success == False` gives `res.status` diagnostic; on `osc`/`ik_pd` robots use `mode="joint_pd"` for joint trajectories and `osc`/`ik_pd` with `q_null` for Cartesian/compliant poses):
```python
import numpy as np
from curobo.types import DeviceCfg, Pose, JointState, GoalToolPose
from curobo.scene import Scene, Cuboid
from curobo.motion_planner import MotionPlannerCfg, MotionPlanner

scene = Scene(cuboid=[])  # add base-frame Cuboid(name=..., pose=[x,y,z,qw,qx,qy,qz], dims=[dx,dy,dz]) measured via observe
planner = MotionPlanner(MotionPlannerCfg.create(robot="{curobo_yml_rel}", scene_model=scene))
goal = GoalToolPose.from_poses({{"{resolved_tool_frame}": Pose.from_list([x, y, z, qw, qx, qy, qz])}})
res = planner.plan_pose(goal, JointState.from_position(DeviceCfg().to_device([q_cur])))
if res and bool(res.success.item()):
    raw = np.asarray(res.get_interpolated_plan().position.tolist(), dtype=np.float64)
    q = raw.reshape(-1, raw.shape[-1])[:, :len(q_cur)]
    idx = np.round(np.linspace(0, len(q) - 1, min(len(q), 64))).astype(int)
    np.save("plan.npy", q[idx])
```
"""
    elif has_curobo:
        per_arm_dof = arm_dof // 2
        arm_arg_hint = ', optional `arm="left"|"right"` (specify explicitly for dual-arm planning)' if dual_arm else ""
        if pilot:
            exec_wp_hint = (
                f'`execute(episode_id=..., dual_arm={{"arm": "left"|"right"}}, q_waypoints_path=...)` (matching planned `arm` for {per_arm_dof}-DoF plans)'
                if dual_arm
                else "`execute(episode_id=..., q_waypoints_path=...)`"
            )
        else:
            exec_wp_hint = (
                f'`execute(episode_id=..., dual_arm={{"arm": "left"|"right"}}, q_waypoints_path=...)` (matching planned `arm`, or inline `dual_arm={{"left_q_waypoints": ...}}`/`{{"right_q_waypoints": ...}}` for {per_arm_dof}-DoF plans)'
                if dual_arm
                else "`execute(episode_id=..., q_waypoints_path=...)` (or `q_waypoints=...`)"
            )
        curobo_section = f"""
### GPU Collision-Aware Planning via MCP (`cuRobo`)
- Exposed **exclusively via read-only MCP tools** (`curobo_plan_motion`, `curobo_solve_ik`) on robot-only `{curobo_yml_rel}` (`tool_frames: ["{resolved_tool_frame}"]`, **zero scene objects/obstacles**). Do **NOT** `import curobo` in bash (CPU-only).
- Pass **world-frame** `target_poses`/`target_pose` and optional `obstacles_world` (measured via `{point_call}`{arm_arg_hint}; do not include the target grasp/contact object itself). Server handles 4×4 world↔base transforms, `collision_margin_m`, and reports `start_colliding_links` / `goal_colliding_links`. Execute saved `.npy` via {exec_wp_hint} (switch `osc`/`ik_pd` robots to `mode="joint_pd"` for joint targets).
"""

    if has_curobo and curobo_interface == "lib":
        planner_hint = f"Python `import curobo` (`{curobo_yml_rel}`)"
    elif has_curobo:
        planner_hint = f"MCP `curobo_plan_motion` / `curobo_solve_ik` (or `{mjcf_rel or spec_rel}`)"
    elif mjcf_rel:
        planner_hint = f"local CPU MuJoCo (`{mjcf_rel}`, `mj_forward`, `mj_jacSite`)"
    else:
        planner_hint = f"local kinematics & `{spec_rel}`"

    wrist_cam = next((name for name in ("robot0_eye_in_hand", "wrist", "right_camera") if name in camera_names), None)
    g_range = list(gripper_width_range_m) if gripper_width_range_m is not None else [0.0, 0.08]
    g_min_str = f"{float(g_range[0]):.4g}"
    g_max_str = f"{float(g_range[1]):.4g}"

    def _fmt_q(q_list: list[float]) -> str:
        return "[" + ", ".join(f"{float(x):.6g}" for x in q_list) + "]"

    camera_contract = (
        "see the capture manifest for capture-time camera extrinsics"
        if pilot else (
            f"see `{spec_rel}` and `camera_frames` on initial `observe()` for camera extrinsics; "
            "`observe(point_queries=...)` always unprojects using live camera poses"
        )
    )
    sdk_explore_clause = (
        "actively inspect `robot_sdk/` and write/adapt helper scripts in `./`"
        if has_robot_sdk
        else "write/adapt helper scripts in `./`"
    )
    if has_gripper:
        is_aloha = ("aloha" in rn_low) or ("agilex" in rn_low)
        is_panda_torque = supports_direct_torque and ("panda" in rn_low)
        is_panda_kinematic = (not supports_direct_torque) and ("panda" in rn_low)
        is_vlabench = "vlabench" in rn_low
        _has_gripper_world_bounds = (
            bool(has_gripper_world_bounds)
            if has_gripper_world_bounds is not None
            else (
                is_panda_torque
                and not any(k in rn_low for k in ("robomme", "molmospaces"))
            )
        )
        if is_panda_torque:
            if isinstance(downward_quat_presets, dict) and "jaws_world_x" in downward_quat_presets and "jaws_world_y" in downward_quat_presets:
                q_x = downward_quat_presets["jaws_world_x"]
                q_y = downward_quat_presets["jaws_world_y"]
            else:
                auto_p = downward_presets_from_base_to_world(T_bw)
                q_x = auto_p["jaws_world_y"] if is_vlabench else auto_p["jaws_world_x"]
                q_y = auto_p["jaws_world_x"] if is_vlabench else auto_p["jaws_world_y"]
            live_bounds_note = (
                ' Live `observe().state["gripper_world_bounds"]`, `curobo_solve_ik`/`curobo_plan_motion` (`goal_gripper_world_bounds`, even on collision failure), '
                'and one-line `control_math.gripper_world_bounds(pos, quat, width)` (auto-loads `robot/robot_spec.json` — call it instead of hand-calculating pad offsets) '
                "report exact world-frame `pad_aabb_world_m` (outer union AABB of both pads for table/obstacle clearance), "
                "`pad_boxes_world_m` (individual world AABB of each pad `[pad0, pad1]` for per-pad inner/outer faces), "
                "`pad_centers_world_m`, `distal_tip_center_world_m`, `palm_box_aabb_world_m`, `tool_z_axis_world`, and `jaw_closing_axis_world`."
                if _has_gripper_world_bounds
                else ""
            )
            if is_vlabench:
                ee_detail = (
                    f"  - `ee_pos_m` is the VLABench `franka/end_effector` reference (`gripper_width_m` in `[{g_min_str}, {g_max_str}] m`; `{g_max_str}` = open, `{g_min_str}` = closed; nominal open pad midpoint is `[0, 0.001, 0.0064] m` in EE frame).\n"
                    f"  - **Static pad & finger geometry in `franka/end_effector` frame** (also in `{spec_rel}`): tool `+z` points toward fingertips, fingers open/close along EE **±Y** (`pad` half-extents `[0.008, 0.004, 0.008] m`, distal tip overhang `+0.01925 m`).{live_bounds_note}\n"
                    f"  - **Palm housing overhang (`franka/hand`)**: `±0.1023 m` along EE `±Y` and `±0.0320 m` along `±X` (`z in [-0.1190, -0.0270] m`) — keep clear of rims/walls/appliances.\n"
                    f"  - **World-frame downward `quat_wxyz` presets** (tool `+z` -> world `-z`, local `±Y` jaws): `{_fmt_q(q_x)}` (fingers close along **world ±X**), `{_fmt_q(q_y)}` (fingers close along **world ±Y**). Omitting `quat_wxyz` and `euler_xyz` in `PoseTarget` **holds the current end-effector orientation**."
                )
            else:
                ee_detail = (
                    f"  - `ee_pos_m` sits at the **midpoint between the two finger pads** (`gripper_width_m` in `[{g_min_str}, {g_max_str}] m`; `{g_max_str}` = fully open, `{g_min_str}` = closed).\n"
                    f"  - **Static pad & finger geometry in `grip_site` frame** (also in `{spec_rel}`): tool `+z` points toward fingertips, fingers open/close along `grip_site` **±X** (`pad` half-extents `[0.004, 0.008, 0.008] m`, pad spans `z in [-0.0116, +0.0044] m`).{live_bounds_note}\n"
                    f"  - **Palm housing overhang (`gripper0_hand_collision`)**: `±0.102 m` (20.4 cm wide) along `grip_site` `±X` and `±0.032 m` (6.3 cm thick) along `±Y` starting `3.1 cm` behind `grip_site` (`z in [-0.123, -0.031] m`) — keep clear of rims/walls/cabinet doors.\n"
                    f"  - **World-frame downward `quat_wxyz` presets** (nearest antipodes to `q_home` for this base yaw; tool `+z` -> world `-z`): `{_fmt_q(q_x)}` (fingers close along **world ±X**), `{_fmt_q(q_y)}` (fingers close along **world ±Y**). Omitting `quat_wxyz` and `euler_xyz` in `PoseTarget` **holds the current end-effector orientation**."
                )
        elif is_aloha:
            aloha_bounds_note = (
                ' Live `observe().state["arms"][arm]["gripper_world_bounds"]`, `curobo_solve_ik`/`curobo_plan_motion` (`goal_gripper_world_bounds`, even on collision failure), '
                'and one-line `control_math.gripper_world_bounds(pos, quat, width)` (auto-loads `robot/robot_spec.json` — call it instead of hand-calculating pad offsets) '
                "report exact world-frame `pad_aabb_world_m` (outer union AABB of both pads for table/obstacle clearance), "
                "`pad_boxes_world_m` (individual world AABB of each pad `[pad0, pad1]` for per-pad inner/outer faces), "
                "`pad_centers_world_m`, `distal_tip_center_world_m`, `palm_box_aabb_world_m`, `tool_approach_axis_world`, and `jaw_closing_axis_world`."
                if _has_gripper_world_bounds
                else ""
            )
            ee_detail = (
                f"  - Parallel-jaw grippers (`gripper_width_m` in `[{g_min_str}, {g_max_str}] m`; `{g_max_str}` = open, `{g_min_str}` = closed). Virtual TCP (`left_tcp`/`right_tcp` = URDF `ee_link` + 12 cm along local `+X`) has local **`+X` finger approach** and local **`+Y` jaw opening** (see `{spec_rel}` and `arms[arm].tcp_pos_m` / `tcp_quat_wxyz`; `flange_pos_m` is 12 cm behind TCP).\n"
                f"  - **Static finger & palm geometry in TCP frame** (from URDF/STL, also in `{spec_rel}`): distal fingertips protrude **`+3.56 cm` past virtual TCP** along local `+X` (`link7`/`link8` spans `x in [-0.0504, +0.0356] m`, `±0.0306 m` along `±Z`); palm housing (`link6`) sits `4.4 cm` behind TCP (`x in [-0.1210, -0.0439] m`, `±0.087 m` wide along `±Y`).{aloha_bounds_note}\n"
                "  - **Gripper slew & settling**: jaws slew at `0.08/step` at `62.5 Hz` (`~0.20 s` full open/close travel); use `duration_s >= 0.25` when opening/closing grippers and confirm grasps visually (wrist camera + object motion on lift) rather than `gripper_measured_width_m` alone (stiff position-controlled jaws can read ~`0.0` even while holding an object).\n"
                "  - **Default arm**: omitting `dual_arm` in Cartesian `execute` (`ee_poses`) defaults to the **right** arm (`fr_tcp`), whereas top-level 12-DoF `q_target`/`q_waypoints` commands `[left_6, right_6]` when `dual_arm.arm` is omitted/`\"dual\"` (setting `dual_arm.arm=\"left\"|\"right\"` expects 6-DoF for that arm).\n"
                "  - **World-frame ALOHA-AgileX TCP `quat_wxyz` presets** (`approach +X -> world -Z`): top-down jaws **±Y** = `[0.707107, 0.0, 0.707107, 0.0]`; top-down jaws **±X** = `[0.5, 0.5, 0.5, -0.5]` or `[0.5, -0.5, 0.5, 0.5]`; forward horizontal (`+X -> +Y`) = `[0.707107, 0.0, 0.0, 0.707107]`.\n"
                "  - Omitting `quat_wxyz` and `euler_xyz` in `PoseTarget` **holds the current TCP orientation** (note: 6-DoF arms have no redundant 7th DoF, so holding a locked 6D orientation during off-axis or lift moves can hit wrist joint limits `j4`/`j5`)."
            )
        elif is_panda_kinematic:
            ee_detail = (
                f"  - Parallel-jaw gripper (`gripper_width_m` in `[{g_min_str}, {g_max_str}] m`; `{g_max_str}` = open, `{g_min_str}` = closed). TCP frame (`calvin_tcp` / `panda_hand_tcp`) has local **`+Z` finger approach** and local **`±Y` jaw closing** (90° rotated vs robosuite `grip_site`; see `{spec_rel}`).\n"
                "  - **World-frame downward `quat_wxyz` presets** (`tool +z -> world -z`): `[0.0, 1.0, 0.0, 0.0]` (fingers close along **world ±Y**), `[0.0, 0.707107, 0.707107, 0.0]` (fingers close along **world ±X**).\n"
                "  - Omitting `quat_wxyz` and `euler_xyz` in `PoseTarget` **holds the current end-effector orientation**."
            )
        else:
            ee_detail = (
                f"  - Parallel-jaw gripper (`gripper_width_m` in `[{g_min_str}, {g_max_str}] m`; `{g_max_str}` = open, `{g_min_str}` = closed). Check `{spec_rel}` for exact EE frame axes and camera extrinsics.\n"
                "  - Omitting `quat_wxyz` and `euler_xyz` in `PoseTarget` **holds the current end-effector orientation**; pass explicit `quat_wxyz` or `euler_xyz` when reorienting."
            )
        dual_clause = (
            f"\n  - **Dual-arm bimanual control**: pass `dual_arm={{left_pose, right_pose, left_q_target, right_q_target, left_q_waypoints, right_q_waypoints, gripper_left, gripper_right, arm}}` to `execute` (check `{spec_rel}` for per-arm base transforms and joint limits)."
            if dual_arm
            else ""
        )
        if _gripper_mode == "binary":
            gripper_cmd_line = (
                '  - Control fingers via `execute(..., gripper="open" | "close")` (**binary gripper**: numeric widths are thresholded at `0.04 m`). Passing `gripper` alone holds the current arm pose while actuating the fingers.'
            )
        else:
            gripper_cmd_line = (
                f'  - Control fingers via `execute(..., gripper="open" | "close" | <width_m in {g_min_str}..{g_max_str}>)`. Passing `gripper` alone holds the current arm pose while actuating the fingers.'
            )
        camera_line = f"Wrist/primary camera: `{wrist_cam}`" if wrist_cam else f"Camera views: {cam_list_str}"
        ee_section = f"""- **End-effector & gripper (`{robot_name}`)**:
{ee_detail}
  - {camera_line} ({camera_contract}).
{gripper_cmd_line}{dual_clause}"""
        ctrl_step_note = (
            "use `set_controller` and `execute(..., gripper=...)`"
            if can_ctrl
            else "use `execute(..., gripper=...)`"
        )
        gripper_bounds_clause = (
            " (e.g. `control_math.gripper_world_bounds`)"
            if _has_gripper_world_bounds
            else ""
        )
        workflow_section = f"""## Closed-Loop Workflow (Time Limit: {int(timeout_s)} s — Ample Time to Explore)
- Observe first, plan via {planner_hint}, execute bounded segments ({ctrl_step_note}), verify `gripper_width_m` + residuals/traces, and call `submit`.
- **Tooling & exploration**: You have ample wall-clock time ({int(timeout_s)} s) — do not rush or guess. `observe`, `bash` Python/NumPy, and short bounded probes{' (e.g. `execute(..., stop_conditions={"max_force_n": 15})`, halting cleanly without incrementing `force_violation_steps`)' if _has_ft_sensor else ''} take `< 1 s`; offload 3D/SE(3)/AABB math{gripper_bounds_clause} to Python rather than long CoT, and whenever stuck, {sdk_explore_clause}."""
    elif _is_wiper:
        ee_section = f"""- **Wiper pad geometry** (`gripper0_right_grip_site` / `ee_pos_m`):
  - The EE site lies directly on the **bottom contact plane** of the wiper pad (`z_offset = 0.000 m`).
  - Pad footprint in tool frame (`grip_site`) is `0.12 m (tool x) × 0.06 m (tool y) × 0.03 m (thickness)` — i.e. `0.06 m (world x) × 0.12 m (world y)` at `q_home` (`quat_wxyz ≈ [0, 0.7071, 0.7071, 0]`), and `0.12 m (world x) × 0.06 m (world y)` at `[0, 1, 0, 0]` (`90°` rotated about world `Z`).
  - {WIPE_MARKER_RULE}
  - Omitting both `quat_wxyz` and `euler_xyz` in `PoseTarget` holds current EE orientation. At `q_home`, the wiper pad is already flat-downward (`-Z`) at `quat_wxyz ≈ [0, 0.7071, 0.7071, 0]`; `[0, 1, 0, 0]` is also flat-downward rotated `90°` about world `Z`.
  - Contact wiping requires the pad roughly flat downward (`R_ee[2, 2] <= -0.80`, within ~35 deg of straight down)."""
        wiper_ctrl_clause = (
            f"switch/tune your {control_hz:g} Hz controller (`osc` with `force_target_z_n` + `compliance_z=true`, `ik_pd`, `joint_pd`, or `custom_torque`)"
            if can_ctrl
            else "execute bounded `ee_poses` segments using the fixed default controller"
        )
        workflow_section = f"""## Closed-Loop Workflow (Time Limit: {int(timeout_s)} s — Ample Time to Explore)
- Observe first, plan via {planner_hint}, {wiper_ctrl_clause} to keep contact force inside the disclosed `[F_min, F_max]` wiping window, verify both patches + force/traces, and call `submit`.
- **Tooling & exploration**: You have ample wall-clock time ({int(timeout_s)} s) — do not rush or guess. `observe`, `bash` Python/NumPy, and short bounded probes{' (e.g. `execute(..., stop_conditions={"max_force_n": 15})`, halting cleanly without incrementing `force_violation_steps`)' if _has_ft_sensor else ''} take `< 1 s`; offload 3D/SE(3)/AABB math to Python rather than long CoT, and whenever stuck, {sdk_explore_clause}."""
    else:
        # Non-prehensile, non-wiper tool (e.g. ManiSkill3 panda_stick on PushT-v1).
        ee_section = f"""- **End-effector (`{robot_name}`)**:
  - **Non-prehensile end-effector** (no controllable gripper/fingers; do NOT pass `gripper=...` to `execute`). Check `{spec_rel}` for exact EE link (`{resolved_tool_frame}`) and frame conventions.
  - Omitting `quat_wxyz` and `euler_xyz` in `PoseTarget` **holds the current end-effector orientation**; pass explicit `quat_wxyz` or `euler_xyz` when reorienting.
  - Camera views: {cam_list_str} ({camera_contract})."""
        non_grip_ctrl = (
            "use `set_controller` and `execute`" if can_ctrl else "use `execute`"
        )
        workflow_section = f"""## Closed-Loop Workflow (Time Limit: {int(timeout_s)} s — Ample Time to Explore)
- Observe first, plan via {planner_hint}, {non_grip_ctrl} in bounded segments, verify visual progress + residuals/traces, and call `submit`.
- **Tooling & exploration**: You have ample wall-clock time ({int(timeout_s)} s) — do not rush or guess. `observe`, `bash` Python/NumPy, and short bounded probes take `< 1 s`; offload 3D/SE(3)/AABB math to Python rather than long CoT, and whenever stuck, {sdk_explore_clause}."""

    if dual_arm:
        if isinstance(dual_arm_bases, dict) and ("left" in dual_arm_bases or "right" in dual_arm_bases):
            parts = []
            for side in ("left", "right"):
                if side in dual_arm_bases:
                    T_s = np.asarray(dual_arm_bases[side], dtype=np.float64).reshape(4, 4)
                    xyz_s = [round(float(v), 4) for v in T_s[:3, 3]]
                    id_s = bool(np.allclose(T_s[:3, :3], np.eye(3), atol=1e-4))
                    rot_txt = "identity rotation" if id_s else f"non-identity rotation (4×4 in `{spec_rel}` `arms.{side}.base_to_world`)"
                    parts.append(f"**{side}** at world `{xyz_s} m` ({rot_txt})")
            base_line = (
                f"- **Base frames (dual-arm)**: {'; '.join(parts)}. "
                "`observe(point_queries=...)` returns `world_pos_m`, `left_base_pos_m`, and `right_base_pos_m`."
            )
        else:
            base_line = (
                f"- **Base frames (dual-arm)**: separate **left** and **right** arm base frames "
                f"(full 4×4 `arms.left.base_to_world` and `arms.right.base_to_world` in `{spec_rel}`; "
                "`observe(point_queries=...)` returns `world_pos_m`, `left_base_pos_m`, and `right_base_pos_m`)."
            )
    elif is_identity_rot:
        base_line = f"- **Base frame**: fixed at world `{base_xyz} m` (identity rotation, so `base_pos_m = world_pos_m - {base_xyz}`)."
    else:
        base_line = (
            f"- **Base frame**: origin at world `{base_xyz} m` with **non-identity base rotation** "
            f"(full 4×4 `base_to_world` is in `{spec_rel}`; transform via `p_base = R_wb^T @ (p_world - t_wb)`, "
            "or use `base_pos_m` returned directly by `observe(point_queries=...)`)."
        )

    if pilot:
        base_line = "- **Base frames**: convert world coordinates with `control_math.world_to_base(world_xyz, base_to_world)` using the capture manifest's `base_to_world` matrices."

    cam_frames_line = ""
    if not pilot and isinstance(camera_frames, dict) and camera_frames:
        cam_bits = []
        for cname, cf in camera_frames.items():
            hint = cf.get("axis_hint", "")
            fixed_tag = "fixed" if cf.get("fixed_in_episode", True) else "moving"
            cam_bits.append(f"`{cname}` ({fixed_tag}: {hint})")
        cam_frames_line = f"\n- **Camera world-axis summary** (also returned in `camera_frames` on initial `observe()`): {'; '.join(cam_bits)}."

    torque_clause = (
        f"; actuator torque limits `{[round(float(x), 3) for x in torque_limits_nm]} N·m`"
        if torque_limits_nm
        else ""
    )
    ws_files = ", ".join(
        f"`{p}`"
        for p in [mjcf_rel, spec_rel, curobo_yml_rel if has_curobo else None]
        if p
    )
    sim_label = "MuJoCo simulation" if supports_direct_torque else "simulation"

    ft_state_clause = (
        ", `wrench_world_n_nm` `[fx,fy,fz (N), tx,ty,tz (N·m)]` (pressing down produces positive `+fz`)"
        if _has_ft_sensor
        else ""
    )
    ft_stop_clause = (
        f", `max_force_n` [{MAX_FORCE_RETREAT_GRACE}], `min_force_n` [contact-loss floor]"
        if _has_ft_sensor
        else ""
    )
    ft_absence_note = (
        " (no live F/T sensor on this environment: `has_ft_sensor=false`, so `force_target_z_n`/`max_force_n`/`min_force_n` are unavailable)"
        if (supports_direct_torque and not _has_ft_sensor)
        else ""
    )
    disp_w, disp_h = int(image_width) * 2, int(image_height) * 2
    py_str = str(python_bin or "python3")
    if py_str.startswith(("/root/", "/mnt/")):
        py_name = Path(py_str).name or "python3"
        python_display = f"`python3` / `{py_name}` (on `PATH`)"
    else:
        python_display = f"`python3` (`{py_str}`)"
    gripper_exec_note = (
        ', plus optional `gripper="open"|"close"` (binary)'
        if (has_gripper and _gripper_mode == "binary")
        else (', plus optional `gripper="open"|"close"|width_m`' if has_gripper else "")
    )

    observe_line = f"""- `observe`: {cam_list_str}, native `{image_width}×{image_height}` (both `observe` and `execute(include_images=true)` return 2× `{disp_w}×{disp_h}` overlays with yellow native `0..{image_width - 1} x 0..{image_height - 1}` rulers). Pass up to 128 `point_queries` using yellow native ruler pixels (NEVER 2× display PNG dims) or `"normalized": true` `[0,1]` to get `world_pos_m` & `base_pos_m`. Call 1 (or `include_static=true` after compaction) returns `task`, `robot_workspace`, `active_controller`, `image_native_wh`, `display_scale`, and `camera_frames`."""
    motion_note = ""
    observe_cadence = (
        "If an object is occluded by the wrist, move the arm slightly via execute to clear the view."
    )
    if pilot:
        cam0 = camera_names[0] if camera_names else "frontview"
        observe_line = f"""- `observe()`: clean native 1× PNGs (`delivery="images"` attaches, `delivery="files"` saves only, `delivery="state"` skips rendering); `active_controller` is returned on the first `observe()` and whenever changed via `set_controller`. Unproject 1–128 total points from a saved capture via `observe(capture_id="call_NNN", point_queries={{"{cam0}": [[0.5, 0.25]]}})` (omit `delivery`/`camera_names`/`resolution`; normalized `[0,0]` top-left to `[1,1]` bottom-right) -> `points[cam]` with `pixel_xy`, `depth_m`, `world_pos_m` (stays valid after wrist motion). For dense grids, point clouds, or base-frame conversion, use `control_math.unproject_capture(...)` and `control_math.world_to_base(...)` directly on `obs/call_NNN/`. Read `obs/episode_metadata.json` & `obs/latest.json` (latest capture pointer + `active_controller`; `obs/call_NNN/cameras.json` calibrated RGB + axial metric depth; last 64 captures are retained)."""
        motion_note = (
            " `execute` renders no images (call `observe` afterward)."
            + (
                " Use `q_waypoints_path` alone for `.npy`/`.json` (1–64 rows, <=128 KiB, over `duration_s`) "
                "or `.npz` (tick-native, 1–3000 rows, <=2 MiB, `q` + `dt_s`/`timestamps_s` or 1 row/tick "
                "capped by `duration_s`, optional `gripper`/`gripper_left`/`gripper_right`)."
                if _supports_joint
                else ""
            )
        )
        observe_cadence = "If an object is occluded by the wrist, move the arm slightly and capture a new view."
    criteria_ref = (
        " Symbolic acceptance criteria are in `robot/success_criteria.json` (and upstream checker + "
        "articulated-fixture `update_state()` mechanics in `robot/task_checker.py` when present)."
        if has_success_criteria
        else ""
    )
    sdk_curobo_ref = ", cuRobo bridge," if has_curobo else ""
    ws_curobo_lib = ", `curobo`" if (has_curobo and curobo_interface == "lib") else ""
    sdk_inspect_targets = (
        "`robot_sdk/`, `robot/robot_spec.json`, or `robot/task_checker.py`"
        if has_success_criteria
        else "`robot_sdk/` or `robot/robot_spec.json`"
    )
    osc_limits_ref = " & `osc_builtin_limits`" if supports_direct_torque else ""
    sdk_clause = (
        " Actively use `robot_sdk/` (`control_math.py`, controllers, "
        f"`execute`/`observe`, schemas{sdk_curobo_ref} `verifier.py`) and `robot/robot_spec.json` "
        f"(`gripper_geometry`{osc_limits_ref}): import helpers directly (`import control_math`), "
        "or copy/adapt any module from `robot_sdk/` into `./` to build task-specific helpers and custom controllers. "
        f"If a tool, controller, or fixture behaves unexpectedly, inspect the relevant file in {sdk_inspect_targets}.{criteria_ref}"
        if has_robot_sdk
        else criteria_ref
    )
    sandbox_clause = (
        " Write scratch files under `./` or `$TMPDIR`, NOT `/tmp` (OS sandbox blocks host `/tmp` and privileged host/benchmark/run dirs)."
        if kernel_sandbox
        else " Write scratch files under `./` or `$TMPDIR` (not `/tmp`)."
    )
    return f"""\
You are a roboticist controlling a {arm_dof}-DoF {robot_name} robot in a persistent {sim_label}.

## Static Robot & Measurement Contract (Episode-Invariant)
{base_line}
{ee_section}{cam_frames_line}
- **Joint ordering & control rate**: {arm_dof} arm joints (see `{spec_rel}` for `joint_names`, `joint_limits_rad`, `q_home_rad`) in radians (`dq` in rad/s){torque_clause}; control rate `{control_hz:g} Hz` (`dt = {dt_s:.4g} s`).
- **State units** (omitted from per-step payloads to save context): `q` rad, `dq` rad/s, `ee_pos_m` m (world), `ee_quat_wxyz` unit `[w,x,y,z]` (world){ft_state_clause}{', `gripper_width_m` m' if has_gripper else ''}{ft_absence_note}.
- **Local workstation**: coding tools (`read`, `bash`, `edit`, `write`) + {python_display} (`numpy`, `scipy`, `PIL`{', `mujoco`' if mjcf_rel else ''}{ws_curobo_lib}; CPU-only `CUDA_VISIBLE_DEVICES=""`). Robot-only workspace files: {ws_files} (ZERO privileged scene coordinates, obstacle geometry, or live GT).{sdk_clause} Each `execute` writes a `.npz` trace (`t`, `q`, `dq`, `ee_pos`, `ee_quat_wxyz`, `target_ee_pos`, `wrench_world`, `cmd_torque`, `actuator_force`, `torque_sat_ratio`, `force_norm_n`) under `.eta-obs/<episode_id>/`.{sandbox_clause}
{curobo_section}
## Persistent-World MCP Tools (`{MCP_SERVER_KEY}`)
{observe_line}
{ctrl_line}- `execute`: bounded segment (`duration_s` `{MIN_SEGMENT_DURATION_S:g}..{MAX_SEGMENT_DURATION_S:g} s`; see tool schema for targets/options){gripper_exec_note}; optional `stop_conditions` (`pos_tol_m`, `ori_tol_rad`, `q_tol_rad`{ft_stop_clause}).{' Returns 3D `peak_force_world_n` & `final_force_world_n` alongside `force_peak_n`/`force_mean_n`.' if _has_ft_sensor else ''} Runner safety stops halt motion without rolling back world state or `episode_safety` counters.{motion_note}
- `submit`: Episode trace is now sealed (`done=true`) once called; do NOT call further MCP tools or bash commands — output your final response immediately.

{workflow_section}
{observe_cadence}
"""


def build_initial_user_prompt(
    episode_id: str,
    *,
    has_gripper: bool = False,
    has_curobo: bool = False,
    curobo_interface: Literal["mcp", "lib"] = "mcp",
    camera_names: tuple[str, ...] | list[str] = ("frontview", "sideview"),
    robot_name: str | None = None,
    arm_dof: int | None = None,
    can_set_controller: bool = True,
    supports_direct_torque: bool = True,
    dual_arm: bool = False,
    variant_family: str | None = None,
    is_wiper: bool | None = None,
    tool_contract: Literal["v1", "legacy_pilot", "clean"] = "clean",
    success_criteria: dict[str, Any] | None = None,
    has_robot_sdk: bool = False,
) -> str:
    from .success_criteria import format_success_criteria_prompt_block

    criteria_block = format_success_criteria_prompt_block(success_criteria, has_robot_sdk=has_robot_sdk)
    criteria_suffix = f"\n\n{criteria_block}" if criteria_block else ""
    if tool_contract == "clean":
        return f"Read `obs/episode_metadata.json` for the task and call `observe()`.{criteria_suffix}"
    if tool_contract == "legacy_pilot":
        return (
            f"Episode `{episode_id}`. Read `obs/episode_metadata.json` and call `observe()`."
            f"{criteria_suffix}"
        )
    rn_low = str(robot_name or "").lower()
    if is_wiper is not None:
        _is_wiper = bool(is_wiper)
    elif variant_family is not None:
        _is_wiper = variant_family in ("panda_obstacle_wipe_v1", "panda_wipe_contact_v1")
    else:
        _is_wiper = (not has_gripper) and supports_direct_torque and ("stick" not in rn_low)

    can_ctrl = can_set_controller and supports_direct_torque
    cam_str = ", ".join(f"`{c}`" for c in camera_names)
    if has_curobo and curobo_interface == "lib":
        plan_str = "with Python `import curobo` or local kinematics"
    elif has_curobo:
        plan_str = "with MCP `curobo_plan_motion` / `curobo_solve_ik` or local kinematics"
    elif supports_direct_torque:
        plan_str = "with local MuJoCo kinematics"
    else:
        plan_str = "with local kinematics and `robot/robot_spec.json`"
    if has_gripper:
        exec_str = (
            "use `set_controller` and `execute(..., gripper=...)`"
            if can_ctrl
            else ("use `execute(..., dual_arm=...)` / `execute(..., gripper=...)`" if dual_arm else "use `execute(..., gripper=...)`")
        )
        robot_clause = f" ({arm_dof}-DoF {robot_name})" if (robot_name and arm_dof) else ""
        return (
            f"Episode `{episode_id}` has started in the persistent simulation{robot_clause}. "
            f"Call `observe` first to inspect {cam_str} and read the task instructions, "
            "then batch-query key landmark pixels with `observe(point_queries=[...])` to get 3D world & "
            f"robot-base coordinates directly. Plan motion ({plan_str}), "
            f"{exec_str} to complete the manipulation task cleanly, "
            f"and call `submit` once visually verified.{criteria_suffix}"
        )
    if _is_wiper:
        ctrl_clause = (
            "configure/adjust your controller for compliant contact-rich wiping"
            if can_ctrl
            else "execute bounded segments with the fixed default controller for contact-rich wiping"
        )
        return (
            f"Episode `{episode_id}` has started in the persistent simulation. "
            f"Call `observe` first to inspect {cam_str} and read the task bounds, "
            "then batch-query landmark pixels with `observe(point_queries=[...])` to get 3D world & "
            f"robot-base coordinates directly. Plan motion, {ctrl_clause} "
            "across both dirt patches (blue on -y and teal on +y) within the force window, "
            f"and call `submit` when visibly clean.{criteria_suffix}"
        )
    robot_clause = f" ({arm_dof}-DoF {robot_name})" if (robot_name and arm_dof) else ""
    exec_str = "use `set_controller` and `execute`" if can_ctrl else "use `execute`"
    return (
        f"Episode `{episode_id}` has started in the persistent simulation{robot_clause}. "
        f"Call `observe` first to inspect {cam_str} and read the task instructions, "
        "then batch-query key landmark pixels with `observe(point_queries=[...])` to get 3D world & "
        f"robot-base coordinates directly. Plan motion ({plan_str}), "
        f"{exec_str} with the non-prehensile end-effector to complete the task cleanly, "
        f"and call `submit` once visually verified.{criteria_suffix}"
    )


def build_prompts_from_metadata(
    meta: dict[str, Any],
    *,
    episode_id: str,
    python_bin: str,
    profile: str,
    timeout_s: float,
    has_curobo: bool = False,
    curobo_interface: Literal["mcp", "lib"] = "mcp",
    tool_contract: Literal["v1", "legacy_pilot", "clean"] = "clean",
    has_robot_sdk: bool = True,
    kernel_sandbox: bool = False,
) -> tuple[str, str]:
    """Build (system_prompt, initial_user_prompt) from ``ControlV1Backend.prompt_metadata()``."""
    sys_prompt = build_agent_system_prompt(
        python_bin=python_bin,
        profile=profile,
        timeout_s=timeout_s,
        has_curobo=has_curobo,
        curobo_interface=curobo_interface,
        has_gripper=meta["has_gripper"],
        base_pos=meta["base_pos"],
        camera_names=meta["camera_names"],
        robot_workspace_rel=meta["robot_workspace_rel"],
        robot_name=meta["robot_name"],
        arm_dof=meta["arm_dof"],
        image_width=meta["image_width"],
        image_height=meta["image_height"],
        control_hz=meta["control_hz"],
        can_set_controller=meta["can_set_controller"],
        supports_direct_torque=meta["supports_direct_torque"],
        dual_arm=meta["dual_arm"],
        gripper_width_range_m=meta["gripper_width_range_m"],
        torque_limits_nm=meta["torque_limits_nm"],
        base_to_world=meta["base_to_world"],
        supported_control_modes=meta["supported_control_modes"],
        variant_family=meta.get("variant_family"),
        is_wiper=meta.get("is_wiper"),
        has_ft_sensor=meta.get("has_ft_sensor"),
        gripper_mode=meta.get("gripper_mode"),
        tool_frame=meta.get("tool_frame"),
        downward_quat_presets=meta.get("downward_quat_presets"),
        dual_arm_bases=meta.get("dual_arm_bases"),
        camera_frames=meta.get("camera_frames"),
        supports_ee_pose_targets=meta.get("supports_ee_pose_targets"),
        supports_joint_targets=meta.get("supports_joint_targets"),
        tool_contract=tool_contract,
        has_robot_sdk=has_robot_sdk,
        kernel_sandbox=kernel_sandbox,
        has_success_criteria=bool(meta.get("success_criteria")),
        has_gripper_world_bounds=meta.get("has_gripper_world_bounds"),
    )
    user_prompt = build_initial_user_prompt(
        episode_id,
        has_gripper=meta["has_gripper"],
        has_curobo=has_curobo,
        curobo_interface=curobo_interface,
        camera_names=meta["camera_names"],
        robot_name=meta["robot_name"],
        arm_dof=meta["arm_dof"],
        can_set_controller=meta["can_set_controller"],
        supports_direct_torque=meta["supports_direct_torque"],
        dual_arm=meta["dual_arm"],
        variant_family=meta.get("variant_family"),
        is_wiper=meta.get("is_wiper"),
        tool_contract=tool_contract,
        success_criteria=meta.get("success_criteria"),
        has_robot_sdk=has_robot_sdk,
    )
    return sys_prompt, user_prompt


async def run_pi_control_v1_episode(
    *,
    episode_id: str,
    variant: str,
    seed: int,
    output_dir: Path | str,
    profile: str = "full",
    model: str = DEFAULT_QWEN_MODEL,
    thinking: str = "medium",
    timeout_s: float = 420.0,
    pi_bin: str = "pi",
    python_bin: str | None = None,
    expose_depth_files: bool = False,
    tool_contract: Literal["v1", "legacy_pilot", "clean"] = "clean",
) -> dict[str, Any]:
    """Run one complete closed-loop episode with Qwen in Pi against the 4-tool MCP v1 server."""
    out_dir = Path(output_dir).resolve()
    workspace_dir = out_dir / "workspace"
    artifact_dir = out_dir / "artifacts"
    rig_dir = out_dir / "rig_pi"
    sessions_dir = out_dir / "sessions"
    for d in (workspace_dir, artifact_dir, rig_dir, sessions_dir):
        d.mkdir(parents=True, exist_ok=True)

    py_bin = resolve_venv_python(python_bin)
    py_dir = str(Path(py_bin).parent)
    venv_root = Path(py_bin).parent.parent

    # Copy user's pi catalog models.json + auth.json into isolated PI_CODING_AGENT_DIR so
    # pi can authenticate to sglang-qwen38 without touching ~/.pi/agent/mcp.json!
    user_pi_agent = Path.home() / ".pi" / "agent"
    for fname in ("models.json", "auth.json", "settings.json"):
        src = user_pi_agent / fname
        if src.is_file():
            shutil.copy2(src, rig_dir / fname)
    for ext_src in (
        user_pi_agent / "extensions" / "qwen-vl-token-sanitizer.ts",
        Path("/opt/eta-pi-extensions/qwen-vl-token-sanitizer.ts"),
    ):
        if ext_src.is_file():
            ext_dir = rig_dir / "extensions"
            ext_dir.mkdir(exist_ok=True)
            shutil.copy2(ext_src, ext_dir / ext_src.name)
            break

    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(k, None)
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    env["PI_CODING_AGENT_DIR"] = str(rig_dir)
    env["PI_OFFLINE"] = "1"
    env["MUJOCO_GL"] = "egl"
    env["TORCH_COMPILE_DISABLE"] = "1"
    env["PATH"] = f"{py_dir}:{env.get('PATH', '')}"
    if (venv_root / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(venv_root)

    # Deterministic preflight BEFORE instantiating sim or calling the model.
    verify_python_interpreter(py_bin, env=env)
    has_curobo = bool(os.environ.get("ETA_CUROBO_RPC_URL", "").strip()) or detect_curobo_available(
        py_bin, env=env
    )

    backend = ControlV1Backend(
        episode_id=episode_id,
        variant=variant,
        seed=seed,
        workspace_dir=workspace_dir,
        artifact_dir=artifact_dir,
        profile=profile,
        render_offscreen=True,
        expose_depth_files=expose_depth_files,
        tool_contract=tool_contract,
        curobo_mode=has_curobo,
        timeout_s=timeout_s,
    )
    if has_curobo:
        curobo_yml_rel = backend._robot_workspace_rel.get("curobo_yml_path")
        if not curobo_yml_rel or not (workspace_dir / curobo_yml_rel).is_file():
            backend.close()
            raise RuntimeError(
                f"Preflight failed: has_curobo=True but workspace missing curobo_yml_path ({curobo_yml_rel!r})"
            )

    meta = backend.prompt_metadata()

    from eta_runtime.landlock import stage_robot_sdk

    robot_sdk_dir = stage_robot_sdk()
    sdk_link = workspace_dir / "robot_sdk"
    if sdk_link.is_symlink() or sdk_link.exists():
        sdk_link.unlink(missing_ok=True)
    sdk_link.symlink_to(robot_sdk_dir)

    token = secrets.token_urlsafe(24)
    mcp_json_path = rig_dir / "mcp.json"
    sys_prompt, user_prompt = build_prompts_from_metadata(
        meta,
        episode_id=episode_id,
        python_bin=py_bin,
        profile=profile,
        timeout_s=timeout_s,
        has_curobo=has_curobo,
        tool_contract=tool_contract,
        has_robot_sdk=True,
    )
    (artifact_dir / "system_prompt.txt").write_text(sys_prompt, encoding="utf-8")

    events_out = artifact_dir / "pi.events.jsonl"
    stderr_out = artifact_dir / "pi.stderr.log"

    t0 = time.monotonic()
    timed_out = False
    exit_code = -1

    try:
        async with running_control_v1_http_server(
            backend,
            token=token,
            omit_structured_content=(getattr(backend, "tool_contract", "clean") == "legacy_pilot"),
        ) as url:
            mcp_cfg = {
                "mcpServers": {
                    MCP_SERVER_KEY: {
                        "url": url,
                        "headers": {"Authorization": f"Bearer {token}"},
                        "exposure": "direct",
                        "timeout": MCP_TIMEOUT_S,
                    }
                }
            }
            fd = os.open(mcp_json_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(mcp_cfg, fh, indent=2)

            # Enable BOTH built-in coding tools AND our MCP robot tools!
            # Pi's --tools keeps built-ins + MCP tools when listed explicitly.
            allowed_tools = f"read,bash,edit,write,mcp__{MCP_SERVER_KEY}__*"
            argv = [
                pi_bin,
                "-p",
                "--mode",
                "json",
                "--session-dir",
                str(sessions_dir),
                "--session-id",
                episode_id,
                "--no-context-files",
                "--no-skills",
                "--no-prompt-templates",
                "--offline",
                "--model",
                model,
                "--thinking",
                thinking,
                "--tools",
                allowed_tools,
                "--system-prompt",
                sys_prompt,
                user_prompt,
            ]
            with events_out.open("wb") as out_f, stderr_out.open("wb") as err_f:
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=workspace_dir,
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=out_f,
                    stderr=err_f,
                    start_new_session=True,
                )
                try:
                    exit_code = await asyncio.wait_for(proc.wait(), timeout=timeout_s)
                except TimeoutError:
                    timed_out = True
                    _kill_process_group(proc)
                    exit_code = await proc.wait()
                except BaseException:
                    _kill_process_group(proc)
                    if proc.returncode is None:
                        await proc.wait()
                    raise
    finally:
        mcp_json_path.unlink(missing_ok=True)
        verdict = backend.evaluate_offline()
        backend.close()

    wall_s = round(time.monotonic() - t0, 2)

    # Extract token usage & final message from Pi NDJSON stream.
    usage = {"input": 0, "output": 0}
    tool_calls_by_name: dict[str, int] = {}
    final_msg = ""
    stop_reason = None
    if events_out.is_file():
        for line in events_out.read_text(errors="replace").splitlines():
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                continue
            if row.get("type") == "tool_execution_start":
                tname = str(row.get("toolName") or "unknown")
                tool_calls_by_name[tname] = tool_calls_by_name.get(tname, 0) + 1
            elif row.get("type") == "agent_end":
                msgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
                for m in msgs:
                    u = m.get("usage") or {}
                    usage["input"] += int(u.get("input") or 0)
                    usage["output"] += int(u.get("output") or 0)
                if msgs:
                    last = msgs[-1]
                    stop_reason = last.get("stopReason")
                    final_msg = "".join(
                        c.get("text", "") for c in (last.get("content") or []) if isinstance(c, dict)
                    )[:2000]

    summary = {
        "schema_version": SCHEMA_VERSION,
        "schema_hash": schema_hash(),
        "episode_id": episode_id,
        "variant": variant,
        "seed": seed,
        "profile": profile,
        "model": model,
        "thinking": thinking,
        "wall_s": wall_s,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "stop_reason": stop_reason,
        "usage": usage,
        "pi_tool_calls": tool_calls_by_name,
        "final_message": final_msg,
        "verdict": verdict.to_dict(),
        "artifacts": {
            "pi_events": str(events_out),
            "mcp_events": str(artifact_dir / "mcp_events.jsonl"),
            "trace": str(artifact_dir / "trace.npz"),
            "meta": str(artifact_dir / "episode_meta.json"),
            "verdict": str(artifact_dir / "verdict.json"),
            "workspace": str(workspace_dir),
        },
    }
    (artifact_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
