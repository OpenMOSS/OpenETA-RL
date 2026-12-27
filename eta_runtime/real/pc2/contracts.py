"""Capability-driven Real-Robot Control contracts (robot_spec.json, clean MCP schemas, pi prompt).

Single Source of Truth: every limit, mode, gripper model, force-sensor flag, and
camera convention is derived directly from NUC ``get_capabilities()`` + live camera
calibration metadata — zero hand-maintained drift, zero simulation leaks, zero
strategy coaching.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from ..wire import MAX_LINE_BYTES


def joint_waypoint_limit(arm_dof: int) -> int:
    # Budget 24 bytes per binary64 value plus a comma, two row wrappers and 4 KiB for other fields.
    return min(256, (MAX_LINE_BYTES - 4096) // (25 * arm_dof + 4))


def build_real_robot_spec(
    capabilities: dict[str, Any],
    *,
    cameras: dict[str, dict[str, Any]] | None = None,
    urdf_rel: str | None = None,
    mjcf_rel: str | None = None,
    curobo_yml_rel: str | None = None,
    driver_source_rel: str | None = None,
) -> dict[str, Any]:
    """Assemble ``robot/robot_spec.json`` strictly from live NUC capabilities & camera calibration."""
    caps = copy.deepcopy(capabilities)
    dual_arm = bool(caps.get("dual_arm", False))
    safety = caps.get("limits", {}).get("safety", {})
    spec: dict[str, Any] = {
        "schema_version": "eta.control.v1",
        "environment_kind": "real_hardware",
        "robot": str(caps.get("robot", "Real Robot")),
        "embodiment_id": str(caps.get("embodiment_id", "real_robot")),
        "dual_arm": dual_arm,
        "arm_dof": int(caps.get("arm_dof", 7)),
        "urdf_path": urdf_rel,
        "mjcf_path": mjcf_rel,
        "curobo_robot_yml": curobo_yml_rel,
        "driver_source_dir": driver_source_rel,
        "world_frame": str(caps.get("world_frame", "world")),
        "base_to_world": caps.get("base_to_world"),
        "joint_names": caps.get("joint_names"),
        "joint_limits_rad": caps.get("joint_limits_rad"),
        "torque_limits_nm": caps.get("torque_limits_nm"),
        "q_home_rad": caps.get("q_home_rad"),
        "arms": caps.get("arms") if dual_arm else None,
        "gripper_geometry": caps.get("gripper_geometry"),
        "has_gripper": bool(caps.get("has_gripper", False)),
        "runtime_capabilities": {
            "populated_from_rpc": "nuc.get_capabilities()",
            "backend": caps.get("backend"),
            "franky_version": caps.get("franky_version"),
            "blocked_buggy_paths": caps.get("blocked_buggy_paths", []),
            "realtime_loop_hz": caps.get("realtime_loop_hz"),
            "outer_policy_loop_hz": caps.get("outer_policy_loop_hz"),
            "load_configured": caps.get("load_configured"),
            "default_mode": caps.get("default_mode", "joint_traj"),
            "supported_controller_modes": list(caps.get("modes", ())),
            "custom_inner_modes": list(caps.get("custom_inner_modes", ())),
            "supports_anisotropic_6d_gains": bool(caps.get("supports_anisotropic_6d_gains", False)),
            "supports_local_frame_compliance": bool(caps.get("supports_local_frame_compliance", False)),
            "supports_wrench_feedforward": bool(caps.get("supports_wrench_feedforward", False)),
            "supports_per_call_gain_override": bool(caps.get("supports_per_call_gain_override", False)),
            "config_rev": caps.get("config_rev", 1),
        },
        "controller_limits": {k: v for k, v in (caps.get("limits") or {}).items() if k != "safety"},
        "hardware_safety_envelope": safety,
        "force_sensor": {
            "has_ft_sensor": bool(caps.get("has_ft_sensor", False)),
            "primary_source": caps.get("force_source") if caps.get("has_ft_sensor") else None,
            "sign_convention": caps.get("force_sign_convention") if caps.get("has_ft_sensor") else None,
            "command_sign_convention": (
                "robot_on_env_in_world (opposite of measured wrench_world_n_nm; push down -> force_axis='-z' / wrench_ff[2] < 0)"
                if caps.get("has_ft_sensor")
                else None
            ),
        },
        "rotation_conventions": {
            "mcp_and_sdk": "quat_wxyz (unit [w, x, y, z])",
            "euler_xyz": "extrinsic static XYZ rad (R = Rz(yaw) @ Ry(pitch) @ Rx(roll))",
            "nuc_internal": "converted losslessly at RPC boundary",
        },
        "cameras": copy.deepcopy(cameras or {}),
    }
    return {k: v for k, v in spec.items() if v is not None}


def build_real_robot_system_prompt(
    spec: dict[str, Any],
    *,
    python_bin: str = "python3",
    timeout_s: float = 1800.0,
    has_curobo: bool = False,
    available_packages: Sequence[str] = ("numpy", "PIL"),
) -> str:
    """Build a crisp (~2.0–3.2K chars) zero-coaching real-robot ``pi`` system prompt."""
    robot_name = str(spec.get("robot", "Real Robot"))
    dual_arm = bool(spec.get("dual_arm", False))
    arm_dof = int(spec.get("arm_dof", 7))
    world_frame = str(spec.get("world_frame", "world"))
    cameras = sorted((spec.get("cameras") or {}).keys())
    cam_str = ", ".join(f"`{c}`" for c in cameras) if cameras else "(see robot/robot_spec.json)"
    rc = spec.get("runtime_capabilities") or {}
    modes = rc.get("supported_controller_modes") or []
    has_ft = bool((spec.get("force_sensor") or {}).get("has_ft_sensor", False))
    has_gripper = bool(spec.get("has_gripper", False))
    g_model = str((spec.get("gripper_geometry") or {}).get("model") or "")

    dof_tag = "" if f"{arm_dof}-dof" in robot_name.lower() else f" ({arm_dof}-DoF{' dual-arm' if dual_arm else ''})"
    extra_robot_files = [
        lbl
        for key, lbl in (
            ("urdf_path", "URDF"),
            ("mjcf_path", "MJCF"),
            ("curobo_robot_yml", "cuRobo config"),
            ("driver_source_dir", "read-only driver source"),
        )
        if spec.get(key)
    ]
    robot_files_note = (
        f"; {'/'.join(extra_robot_files)} live under `robot/`" if extra_robot_files else ""
    )
    pkg_str = ", ".join(f"`{p}`" for p in available_packages) if available_packages else "`numpy`"
    g_bounds_call = (
        "`sdk.gripper_world_bounds(sdk.read_latest_state(), arm='left'|'right')`"
        if dual_arm
        else "`sdk.gripper_world_bounds(sdk.read_latest_state())`"
    )

    lines = [
        f"You control a real {robot_name}{dof_tag} via MCP and workspace Python.",
        f"Read the task in `obs/episode_metadata.json` and the live hardware/controller/calibration contract in `robot/robot_spec.json` (auto-populated from the controller runtime{robot_files_note}).",
        (
            f"Use `{python_bin}` for local computation ({pkg_str}); write scratch files under `./` or `$TMPDIR`, not `/tmp`. "
            f"Episode wall-clock budget is {timeout_s:g} s.\n"
            'Native visual inspection: `pi`\'s `read(path="*.png")` views any saved PNG directly as a full-resolution image attachment '
            '(e.g. `f.crop_region(box, zoom=3).overlay_grid(step=20).save("work/zoom.png")` or `sdk.project_check({"p": xyz}, save_path="work/check.png")`, then `read`).'
        ),
        (
            f"Cameras: {cam_str}. All MCP poses and unprojected `world_pos_m` use `{world_frame}` (metres, radians, unit `quat_wxyz`; `null` means no valid reading). "
            + (
                "2F-85 finger pads and distal tips advance along tool `+Z` as width closes; use `sdk.gripper_world_bounds`."
                if "2f85" in g_model.lower()
                else ""
            )
            + '\nUse `observe()` for RGB-D captures (`obs/call_NNN/{<cam>_rgb.png,<cam>_depth.npy,cameras.json}`), `observe(delivery="files")` for disk-only capture, '
            '`observe(delivery="state")` for raw proprioception, or `observe(capture_id="call_NNN", point_queries={"<cam>": [[x01, y01], ...]})` for normalized `[0,1]` 3D queries without re-capturing.'
        ),
        (
            "In workspace Python, `import robot_sdk as sdk`:\n"
            + (
                "- `sdk.read_latest_state()` reads `obs/state.json` (`state` with per-arm raw joint/TCP/gripper telemetry, plus `active_controller`); `sdk.read_segment(i)` loads immutable 1-indexed `traces/trace_NNNN.npz`.\n"
                if dual_arm
                else (
                    "- `sdk.read_latest_state()` reads `obs/state.json` (`state` with raw `q`, `dq`, `q_d`, `tau_J_nm`, `tau_ext_hat_nm`, `ee_pos_m`, `ee_quat_wxyz`, "
                    + ("raw `wrench_world_n_nm`/`wrench_valid` & contact flags, " if has_ft else "")
                    + ("`gripper_width_m`/`gripper_object_detected`, " if has_gripper else "")
                    + "plus `active_controller`); `sdk.read_segment(i)` loads immutable 1-indexed `traces/trace_NNNN.npz`.\n"
                )
            )
            + "- `f = sdk.load_capture(camera)` / `sdk.load_all()` loads calibrated `Frame` (`f.at(u, v)` foreground-protected axial-Z unprojection, `f.points(box, mask)`, `f.ray(u, v)`, `f.intersect_plane(u, v, plane)` for horizontal or tilted planes, `f.project(xyz)`, `f.crop_region(box, zoom)`, `f.overlay_grid(step)`), plus `sdk.triangulate(...)`, `sdk.unproject_capture(...)`"
            + (f", {g_bounds_call}" if has_gripper else "")
            + ".\n- SE(3), quaternion (`wxyz` <-> `xyzw` <-> `rpy`), and control/IK primitives live in `robot_sdk.control_math`."
        ),
    ]

    default_mode = str(rc.get("default_mode") or "joint_traj")
    exec_desc = (
        f"Default `execute` runs with zero controller setup using `{default_mode}` ("
        + ("`dual_arm`, `q_waypoints_path`, `stop_conditions`" if dual_arm else "`ee_poses`, `q_target`, `q_waypoints`, `q_waypoints_path`, `gripper`, `stop_conditions`, and optional per-call `kp_pos`/`kp_ori`/`damping`/`wrench_ff` overrides")
        + "; `include_images=false` by default)."
    )
    if modes:
        mode_str = ", ".join(f"`{m}`" for m in modes)
        extras: list[str] = []
        if rc.get("supports_anisotropic_6d_gains"):
            extras.append("anisotropic 6D stiffness/damping")
        if rc.get("supports_local_frame_compliance"):
            extras.append("local tool-frame compliance")
        if rc.get("supports_wrench_feedforward"):
            extras.append("feedforward wrench (robot-on-env in world frame)")
        if "custom" in modes:
            extras.append("closed-loop `custom` `compute_action(obs, goal)` policies")
        exec_desc += (
            f" Opt-in `set_controller` configures persistent {mode_str}"
            + (f" (including {', '.join(extras)})" if extras else "")
            + "."
        )
    if has_curobo:
        exec_desc += " Use `curobo_plan_motion` / `curobo_solve_ik` for collision-checked planning."
    exec_desc += " If the controller reports a hardware fault, stop sending motions and report the fault. Call `submit` when finished."
    lines.append(exec_desc)
    return "\n\n".join(lines)


def build_real_v3_tool_schemas(
    capabilities: dict[str, Any],
    *,
    has_curobo: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build compact (<7.5K total) capability-driven ``clean`` JSON schemas for real hardware."""
    dual_arm = bool(capabilities.get("dual_arm", False))
    arm_dof = int(capabilities.get("arm_dof", 7))
    modes = list(capabilities.get("modes", ("joint_traj",)))
    custom_inner = list(capabilities.get("custom_inner_modes", ()))
    has_ft = bool(capabilities.get("has_ft_sensor", False))
    has_gripper = bool(capabilities.get("has_gripper", False))
    limits = capabilities.get("limits") or {}
    safety = limits.get("safety") or {}
    hard_force_n = float(safety.get("hard_force_abort_n", 35.0))
    seg_max_s = max(
        (float(v.get("segment_max_s", 30.0)) for k, v in limits.items() if k != "safety" and isinstance(v, dict)),
        default=30.0,
    )

    observe_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "delivery": {
                "type": "string",
                "enum": ["images", "files", "state"],
                "description": "images (default), files (disk only), or state (no capture).",
            },
            "camera_names": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            "capture_id": {"type": "string", "pattern": "^call_[0-9]{3,20}$"},
            "point_queries": {
                "type": "object",
                "description": "Normalized [x01, y01] coords in [0, 1] per camera on capture_id (no new capture).",
                "additionalProperties": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number", "minimum": 0.0, "maximum": 1.0}, "minItems": 2, "maxItems": 2},
                    "maxItems": 128,
                },
            },
            "include_state": {"type": "boolean"},
        },
    }

    vec3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    vec4 = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
    vec6 = {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6}
    vec_dof = {"type": "array", "items": {"type": "number"}, "minItems": arm_dof, "maxItems": arm_dof}

    set_ctrl_props: dict[str, Any] = {
        "mode": {"type": "string", "enum": modes},
    }
    if "joint_traj" in modes:
        jt_rdf = (limits.get("joint_traj") or {}).get("relative_dynamics_factor") or [0.05, 1.0]
        set_ctrl_props["relative_dynamics_factor"] = {
            "type": "number",
            "minimum": float(jt_rdf[0]),
            "maximum": float(jt_rdf[1]),
        }
    if any(m in modes for m in ("osc", "cartesian_impedance", "hybrid_force")):
        set_ctrl_props["kp_pos"] = vec3
        set_ctrl_props["kp_ori"] = vec3
        set_ctrl_props["damping"] = vec6
        if capabilities.get("supports_local_frame_compliance"):
            set_ctrl_props["use_local_frame"] = {"type": "boolean"}
        if capabilities.get("supports_wrench_feedforward"):
            set_ctrl_props["wrench_ff"] = {**vec6, "description": "Robot-on-env world wrench [Fx,Fy,Fz,Mx,My,Mz] (opposite of measured wrench_world_n_nm)."}
    if any(m in modes for m in ("osc", "cartesian_impedance", "hybrid_force", "ik_pd")):
        set_ctrl_props["q_null"] = vec_dof
        set_ctrl_props["k_null"] = {"type": "number", "minimum": 0.0}
    if any(m in modes for m in ("joint_pd", "ik_pd")):
        set_ctrl_props["kp_joint"] = vec_dof
        set_ctrl_props["kd_joint"] = vec_dof
    if "joint_pd" in modes and capabilities.get("supports_anisotropic_6d_gains"):
        set_ctrl_props["cartesian_stiffness"] = vec6
        set_ctrl_props["cartesian_damping"] = vec6
    if "hybrid_force" in modes and has_ft:
        hf_lim = (limits.get("hybrid_force") or {}).get("force_target_n") or {}
        hf_min = float(hf_lim.get("min", 0.0))
        hf_max = float(hf_lim.get("max", hard_force_n))
        set_ctrl_props["force_axis"] = {
            "anyOf": [
                {"type": "string", "enum": ["+x", "-x", "+y", "-y", "+z", "-z"]},
                vec3,
            ],
            "description": "Robot-on-env push direction in world frame (e.g. '-z' pushes down).",
        }
        set_ctrl_props["force_target_n"] = {"type": "number", "minimum": hf_min, "maximum": hf_max}
        set_ctrl_props["admittance_damping_ns_m"] = {"type": "number", "minimum": 5.0}
        set_ctrl_props["admittance_stiffness_n_m"] = {"type": "number", "minimum": 0.0}
    if "custom" in modes:
        if custom_inner:
            set_ctrl_props["inner_mode"] = {"type": "string", "enum": custom_inner}
        set_ctrl_props["rate_hz"] = {"type": "number", "minimum": 5.0, "maximum": 100.0}
        if dual_arm:
            if capabilities.get("supports_dual_arm_pose_targets"):
                joint_modes = "/".join(m for m in custom_inner if m in ("joint_pd", "ik_pd"))
                _ret_hint = (f"q_left/q_right ({joint_modes}) or " if joint_modes else "") + "left_pos/left_quat_wxyz/right_pos/right_quat_wxyz"
            else:
                _ret_hint = "q_left/q_right (optional gains={kp_joint,kd_joint}, gripper_left/gripper_right)"
        else:
            parts: list[str] = []
            if any(m in custom_inner for m in ("cartesian_impedance", "osc", "hybrid_force")):
                c_opt = "gains={kp_pos,kp_ori,damping}"
                if capabilities.get("supports_wrench_feedforward"):
                    c_opt += ", wrench_ff"
                if "hybrid_force" in custom_inner:
                    c_opt += ", force_target_n (hybrid_force)"
                parts.append(f"cartesian/osc/hybrid: pos/quat_wxyz ({c_opt})")
            if "joint_pd" in custom_inner:
                parts.append("joint_pd: q_target")
            if "ik_pd" in custom_inner:
                parts.append("ik_pd: q_target or pos/quat_wxyz")
            _ret_hint = "; ".join(parts) or "pos/quat_wxyz or q_target"
        _custom_code_desc = (
            'compute_action(obs, goal) receives elapsed_s and zero-based step; '
            'install tests goal={}, execute passes custom_goal. '
            f'Return dict by inner_mode: {_ret_hint}; optional stop, reason, or {{"stop": True}}.'
        )
        set_ctrl_props["code"] = {"type": "string", "maxLength": 32768, "description": _custom_code_desc}
        set_ctrl_props["code_path"] = {
            "type": "string",
            "maxLength": 256,
            "description": "Workspace-relative .py path defining compute_action(obs, goal); same contract as 'code'.",
        }

    set_controller_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["mode"],
        "properties": set_ctrl_props,
    }

    stop_cond_props: dict[str, Any] = {
        "pos_tol_m": {"type": "number", "minimum": 0.0001, "maximum": 0.5},
        "ori_tol_rad": {"type": "number", "minimum": 0.001, "maximum": 3.2},
        "q_tol_rad": {"type": "number", "minimum": 0.0005, "maximum": 1.5},
        "stop_on_settle": {"type": "boolean"},
        "gripper_on_settle": {"type": "boolean"},
    }
    if has_ft:
        stop_cond_props["max_force_n"] = {"type": "number", "minimum": 0.1, "maximum": hard_force_n}
        stop_cond_props["stop_on_contact_lost"] = {"type": "boolean"}

    pose_item = {
        "type": "object",
        "additionalProperties": False,
        "required": ["pos"],
        "properties": {
            "pos": vec3,
            "quat_wxyz": vec4,
            "euler_xyz": vec3,
            "duration_s": {"type": "number", "minimum": 0.05, "maximum": seg_max_s},
        },
    }

    exec_props: dict[str, Any] = {
        "duration_s": {"type": "number", "minimum": 0.05, "maximum": seg_max_s},
        "stop_conditions": {
            "type": "object",
            "additionalProperties": False,
            "properties": stop_cond_props,
        },
        "include_images": {"type": "boolean"},
        "camera_names": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
    }
    max_rows = joint_waypoint_limit(arm_dof)
    exec_props["q_waypoints_path"] = {"type": "string", "maxLength": 256, "description": f"At most {max_rows} rows."}
    if dual_arm:
        side_dof = arm_dof // 2
        side_q = {"type": "array", "items": {"type": "number"}, "minItems": side_dof, "maxItems": side_dof}
        g_val = {"anyOf": [{"type": "string", "enum": ["open", "close"]}, {"type": "number", "minimum": 0.0, "maximum": 0.15}]}
        dual_props: dict[str, Any] = {
            "arm": {"type": "string", "enum": ["left", "right", "both"]},
            "left_q_target": side_q,
            "right_q_target": side_q,
            "left_q_waypoints": {"type": "array", "items": side_q, "minItems": 1, "maxItems": max_rows},
            "right_q_waypoints": {"type": "array", "items": side_q, "minItems": 1, "maxItems": max_rows},
            "gripper_left": g_val,
            "gripper_right": g_val,
        }
        if capabilities.get("supports_dual_arm_pose_targets"):
            dual_props["left_pose"] = pose_item
            dual_props["right_pose"] = pose_item
        exec_props["dual_arm"] = {
            "type": "object",
            "additionalProperties": False,
            "properties": dual_props,
        }
        if capabilities.get("supports_per_call_gain_override"):
            exec_props["kp_joint"] = vec_dof
            exec_props["kd_joint"] = vec_dof
    else:
        exec_props["ee_poses"] = {"type": "array", "items": pose_item, "minItems": 1, "maxItems": 256}
        exec_props["q_target"] = vec_dof
        exec_props["q_waypoints"] = {"type": "array", "items": vec_dof, "minItems": 1, "maxItems": max_rows}
        if has_gripper:
            max_w = float(((capabilities.get("gripper_geometry") or {}).get("width_range_m") or [0.0, 0.15])[1])
            exec_props["gripper"] = {
                "anyOf": [
                    {"type": "string", "enum": ["open", "close"]},
                    {"type": "number", "minimum": 0.0, "maximum": max_w},
                ]
            }
        if capabilities.get("supports_per_call_gain_override"):
            exec_props["kp_pos"] = vec3
            exec_props["kp_ori"] = vec3
            exec_props["damping"] = vec6
            exec_props["kp_joint"] = vec_dof
            exec_props["kd_joint"] = vec_dof
            if capabilities.get("supports_local_frame_compliance"):
                exec_props["use_local_frame"] = {"type": "boolean"}
            if capabilities.get("supports_wrench_feedforward"):
                exec_props["wrench_ff"] = vec6
            if "joint_traj" in modes:
                jt_rdf = (limits.get("joint_traj") or {}).get("relative_dynamics_factor") or [0.05, 1.0]
                exec_props["relative_dynamics_factor"] = {
                    "type": "number",
                    "minimum": float(jt_rdf[0]),
                    "maximum": float(jt_rdf[1]),
                }
    if "custom" in modes:
        exec_props["custom_goal"] = {"type": "object"}

    execute_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": exec_props,
    }

    submit_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reason": {"type": "string", "maxLength": 512},
            "feedback": {"type": "array", "items": {"type": "string"}, "maxItems": 16},
        },
    }

    schemas: dict[str, dict[str, Any]] = {
        "observe": observe_schema,
        "set_controller": set_controller_schema,
        "execute": execute_schema,
        "submit": submit_schema,
    }
    if has_curobo:
        curobo_pose = {
            "type": "object",
            "additionalProperties": False,
            "required": ["pos"],
            "properties": {"pos": vec3, "quat_wxyz": vec4, "euler_xyz": vec3},
        }
        cuboid = {
            "type": "object",
            "additionalProperties": False,
            "required": ["center_m", "dims_m"],
            "properties": {"name": {"type": "string"}, "center_m": vec3, "dims_m": vec3, "quat_wxyz": vec4},
        }
        schemas["curobo_plan_motion"] = {
            "type": "object",
            "additionalProperties": False,
            "required": ["target_poses"],
            "properties": {
                "target_poses": {"type": "array", "items": curobo_pose, "minItems": 1, "maxItems": 16},
                "obstacles_world": {"type": "array", "items": cuboid, "maxItems": 32},
                **({"arm": {"type": "string", "enum": ["left", "right"]}} if dual_arm else {}),
            },
        }
        schemas["curobo_solve_ik"] = {
            "type": "object",
            "additionalProperties": False,
            "required": ["target_pose"],
            "properties": {
                "target_pose": curobo_pose,
                "obstacles_world": {"type": "array", "items": cuboid, "maxItems": 32},
                **({"arm": {"type": "string", "enum": ["left", "right"]}} if dual_arm else {}),
            },
        }
    return schemas


__all__ = [
    "build_real_robot_spec",
    "build_real_robot_system_prompt",
    "build_real_v3_tool_schemas",
]
