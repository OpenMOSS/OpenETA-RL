"""4-tool MCP 2.2.0 server for ETA closed-loop robot control (v1).

Tools published (profile ``full`` / ``controller_only``):
  1. ``observe``        (readOnly, idempotent)
  2. ``set_controller`` (idempotent, zero sim-time advance, pre-validates custom code)
  3. ``execute``        (destructive, advances persistent world over bounded horizon)
  4. ``submit``         (idempotent, ends episode cleanly)

Ablation profiles ``pose_only`` and ``baseline_move_to`` omit ``set_controller`` so the
agent works with a fixed default stiff controller under an identical observation/execution
surface. Preserves ``eta_runtime/mcp`` v0 completely untouched.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncIterator, Literal

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
from starlette.datastructures import Headers
from starlette.responses import Response

from eta_runtime.mcp.result import CameraFrame, error_result, image_content

from . import SCHEMA_VERSION
from .backend import ControlV1Backend, ExecuteOutcomeV1
from ._backend_observations import _BackendObservations
from .controllers import ControllerParams
from .sandbox import CustomControllerError
from .schemas import (
    MAX_CODE_CHARS,
    MAX_FORCE_RETREAT_GRACE,
    MAX_SEGMENT_DURATION_S,
    MIN_SEGMENT_DURATION_S,
    CameraNamesList,
    ControllerResult,
    DualArmGoal,
    EePosesList,
    EpisodeId,
    ExecuteInput,
    ExecuteResult,
    FeedbackList,
    Joint7JsonList,
    ObservationV1,
    ObserveInputLegacyPilot,
    ObserveInput,
    PointQueriesList,
    QTargetList,
    QWaypointsList,
    SetControllerInput,
    StopConditions,
    StopConditionsNoFT,
    SubmitResultV1,
    Vec3JsonList,
    _sanitize_negative_zero,
    schema_hash,
)


def _v1_tool_result(
    model: BaseModel | dict[str, Any],
    *,
    frames: list[CameraFrame] | None = None,
    omit_structured_content: bool = False,
) -> CallToolResult:
    """Return a compact, non-duplicated tool result (exclude_none JSON + validated structuredContent)."""
    payload = _sanitize_negative_zero(
        model.model_dump(mode="json", exclude_none=True) if isinstance(model, BaseModel) else model
    )
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    content: list[Any] = [TextContent(type="text", text=text)]
    for frame in frames or []:
        content.append(TextContent(type="text", text=f"camera: {frame.name}"))
        content.append(image_content(frame))
    return CallToolResult(
        content=content,
        structured_content=None if omit_structured_content else payload,
        is_error=False,
    )

logger = logging.getLogger(__name__)

SERVER_NAME = "eta-control-v1"
SERVER_VERSION = "1.0.0"

_OBSERVE_ANN = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_SET_CTRL_ANN = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_EXECUTE_ANN = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=False,
    open_world_hint=False,
)
_SUBMIT_ANN = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=True,
    idempotent_hint=True,
    open_world_hint=False,
)


def _episode_mismatch(backend: ControlV1Backend, episode_id: str) -> CallToolResult | None:
    if episode_id == backend.episode_id:
        return None
    return error_result(
        f"Unknown episode_id {episode_id!r}. Active episode is {backend.episode_id!r}."
    )


def _bind_v3_episode(fn, episode_id: str):
    """Bind the single backend episode privately and publish the remaining typed parameters."""
    signature = inspect.signature(fn, eval_str=True)

    async def bound(**kwargs):
        return await fn(episode_id=episode_id, **kwargs)

    bound.__name__ = fn.__name__
    bound.__signature__ = signature.replace(
        parameters=[param for param in signature.parameters.values() if param.name != "episode_id"],
    )
    return bound


def _compact_v3_schema(schema: dict[str, Any]) -> dict[str, Any]:
    definitions = schema.get("$defs", {})

    def compact(node: dict[str, Any], field: str = "") -> dict[str, Any]:
        ref = node.get("$ref")
        if ref is not None:
            return compact(definitions[ref.rsplit("/", 1)[-1]], field)
        if "anyOf" in node:
            options = [
                compact(option, field) for option in node["anyOf"]
                if field == "force_target_z_n" or option.get("type") != "null"
            ]
            return options[0] if len(options) == 1 else {"anyOf": options}
        out = {
            key: value for key, value in node.items()
            if key not in ("$defs", "title", "description", "default", "propertyNames")
            and (key != "additionalProperties" or value is not True)
        }
        if "properties" in out:
            out["properties"] = {name: compact(prop, name) for name, prop in out["properties"].items()}
        for key in ("items", "additionalProperties"):
            if isinstance(out.get(key), dict):
                out[key] = compact(out[key])
        return out

    return compact(schema)


def _v3_core_schema(
    name: str,
    schema: dict[str, Any],
    *,
    arm_dof: int,
    gripper_max_width_m: float = 0.15,
    has_gripper: bool = True,
    supports_ee: bool = True,
    max_ee_poses: int | None = None,
) -> dict[str, Any]:
    """Expose runtime bounds that the shared models validate across fields or per embodiment."""
    compact = _compact_v3_schema(schema)
    props = compact["properties"]
    if name == "observe":
        props["camera_names"]["items"] = {"type": "string"}
        props["camera_names"]["description"] = "Cameras to render (captures only; omit for state/point_queries)."
        props["delivery"]["description"] = "images (default), files (disk only), or state (no render); omit for point_queries."
        props["include_state"]["description"] = (
            "Include state on captures/point_queries (auto until first returned unless false)."
        )
        props["capture_id"] = {
            "type": "string",
            "pattern": "^call_[0-9]{3,20}$",
            "description": "Prior call_NNN for point_queries (auto on captures).",
        }
        props["resolution"]["items"] = {"type": "integer", "multipleOf": 2}
        props["resolution"]["description"] = "[w,h] even ints 160x120..1024x768 (captures only)."
        props["point_queries"].pop("minProperties", None)
        props["point_queries"]["description"] = (
            "{cam:[[x01,y01]]} on capture_id (omit delivery/camera_names/resolution)."
        )
    elif name == "execute":
        joints = (
            {"minItems": 1, "maxItems": 32} if "dual_arm" in props else {"minItems": arm_dof, "maxItems": arm_dof}
        )
        for field in ("q_target", "q_waypoints"):
            if field in props:
                vector = props[field] if field == "q_target" else props[field]["items"]
                vector.update(joints)
        if "gripper" in props:
            props["gripper"]["anyOf"][1].update(minimum=0, maximum=gripper_max_width_m)
            props["gripper"]["description"] = "'open', 'close', or width in m."
        if "ee_poses" in props:
            if max_ee_poses is not None:
                props["ee_poses"]["maxItems"] = max_ee_poses
            props["ee_poses"]["description"] = "World waypoints [{pos, quat_wxyz|euler_xyz?, duration_s?}]."
        if "duration_s" in props:
            props["duration_s"]["description"] = (
                "Seconds (0.01..30; default 1.5 or N*mean timed pose; travel floor may extend)."
            )
        if "q_waypoints_path" in props:
            props["q_waypoints_path"]["description"] = (
                ".npy/.json joints or .npz ticks."
                if "q_target" in props
                else "Cartesian .npz ticks."
            )
        if "stop_conditions" in props:
            props["stop_conditions"]["description"] = "Early-stop thresholds (pos_tol_m, ori_tol_rad, q_tol_rad, etc.)."
        if "dual_arm" in props:
            props["dual_arm"]["description"] = (
                "Dual-arm targets {arm?, left_pose?, right_pose?, gripper_left?, gripper_right?, ...}; "
                "set duration_s at top level."
            )
            arms = props["dual_arm"]["properties"]
            for side in ("left", "right"):
                if supports_ee:
                    arms[f"{side}_pose"]["properties"].pop("duration_s", None)
                else:
                    arms.pop(f"{side}_pose", None)
                if "q_target" in props:
                    arms[f"{side}_q_target"].update(minItems=arm_dof // 2, maxItems=arm_dof // 2)
                    arms[f"{side}_q_waypoints"]["items"].update(minItems=arm_dof // 2, maxItems=arm_dof // 2)
                else:
                    del arms[f"{side}_q_target"], arms[f"{side}_q_waypoints"]
                if has_gripper:
                    arms[f"gripper_{side}"]["anyOf"][1].update(minimum=0, maximum=gripper_max_width_m)
                else:
                    arms.pop(f"gripper_{side}", None)
    elif name == "set_controller":
        if "mode" in props:
            props["mode"]["description"] = "Controller mode; omitted settings persist."
        if "code_path" in props:
            props["code_path"]["description"] = "Workspace file defining compute_action(obs, goal)."
    for field, maximum in (
        ("kp_pos", 1500), ("kp_ori", 600), ("kp_joint", 1000), ("kd_joint", 200), ("null_weights", 10),
    ):
        if field in props:
            props[field]["items"].update(minimum=0, maximum=maximum)
    return compact


def _v3_execute_payload(out: ExecuteOutcomeV1, *, enforce_sim_time: bool) -> dict[str, Any]:
    result = out.result
    obs = result.observation
    payload = {"step": obs.step, "steps_executed": result.steps_executed, "stop_trigger": result.stop_trigger}
    if result.steps_executed and result.trace_path:
        payload["segment"] = int(result.trace_path.rsplit("_", 1)[-1].removesuffix(".npz"))
    state = dict(obs.state)
    safety = {key: count for key, count in state.pop("episode_safety", {}).items() if count > 0}
    if result.stop_trigger != "already_submitted":
        payload["state"] = _BackendObservations._v3_wire_state(state)
    if safety:
        payload["safety"] = safety
    if result.remaining_wall_s is not None:
        payload["remaining_wall_s"] = round(result.remaining_wall_s, 1)
    if enforce_sim_time:
        payload["sim_time_s"] = result.sim_time_end_s
    if result.tolerance_checked is not None:
        payload["waypoints_completed"] = result.waypoints_completed
    for field in ("tolerance_checked", "guard_events", "error"):
        value = getattr(result, field)
        if value:
            payload[field] = value
    if getattr(out, "report_force_peak", False):
        payload["force_peak_n"] = result.force_peak_n
    if result.ik_status:
        payload["ik_status"] = {
            side: {key: entry[key] for key in ("ok", "err", "pos_err_m", "ori_err_rad") if key in entry}
            for side, entry in result.ik_status.items()
        }
    if result.policy_info is not None:
        payload["policy_info"] = result.policy_info
    if obs.done:
        payload["done"] = True
    return payload


def build_control_v1_server(
    backend: ControlV1Backend,
    *,
    omit_structured_content_with_images: bool = False,
    omit_structured_content: bool = False,
) -> MCPServer:
    """Build the versioned 4-tool (or 3-tool kinematic/ablation) MCP server for one episode."""
    contract = getattr(backend, "tool_contract", "clean")
    pilot = contract == "legacy_pilot"
    lean = contract == "clean"
    omit_image_sc = omit_structured_content or omit_structured_content_with_images
    img_w = int(getattr(backend.env, "image_width", 320))
    img_h = int(getattr(backend.env, "image_height", 240))
    arm_dof = int(len(getattr(backend.env, "q_home", [0.0] * 7)))
    has_gripper = bool(getattr(backend.env, "has_gripper", False))
    scene_obj = getattr(backend.env, "scene", None)
    control_dt = getattr(backend, "_control_dt", None)
    raw_hz = (
        getattr(backend.env, "control_hz", None)
        or (1.0 / float(control_dt) if control_dt else None)
        or (getattr(scene_obj, "control_hz", None) if scene_obj is not None else None)
        or 100.0
    )
    control_hz = float(raw_hz)
    if lean:
        instructions = "ETA Robot Control."
    elif pilot:
        instructions = (
            "ETA Closed-Loop Robot Control (legacy_pilot). Read obs/episode_metadata.json for the task "
            "and robot metadata. Use observe for clean captures, state, or saved-capture point queries. "
            "Use execute for motion and submit when done. The offline verifier owns success."
        )
    else:
        ctrl_clause = (
            "Use local Python/MuJoCo on the robot-only files to check kinematics and self-collision, "
            "set_controller to choose/tune OSC, IK+PD, Joint PD, or a custom "
            "torque controller, "
            if backend.can_set_controller
            else "Read robot/robot_spec.json for embodiment kinematics/control modes, use "
        )
        gripper_clause = " (plus optional gripper='open'|'close'|width_m)" if has_gripper else ""
        instructions = (
            f"ETA Closed-Loop Robot Control ({SCHEMA_VERSION}, schema_hash={schema_hash()[:12]}). "
            "Start with observe to get episode_id, RGB images (with pixel coordinate rulers), and robot "
            "workspace paths (robot/robot_spec.json and optional robot MJCF/URDF/cuRobo YAML). Pass point_queries to "
            "observe to mark pixels on any camera view and convert them via metric depth + camera "
            "calibration directly into 3D world_pos_m and base_pos_m coordinates (crosshairs are drawn "
            f"back on the image so you can verify your picks). {ctrl_clause}execute to run bounded "
            f"segments{gripper_clause} in the persistent world, and submit when done. "
            "Tools report measurements only; the offline verifier owns success."
        )
    mcp = MCPServer(
        name=SERVER_NAME,
        title=f"ETA Closed-Loop Robot Control ({contract})",
        version=SERVER_VERSION,
        instructions=instructions,
    )

    has_ft_sensor = bool(getattr(backend, "_has_ft_sensor", getattr(backend, "_supports_direct_torque", False)))
    supports_direct_torque = bool(getattr(backend, "_supports_direct_torque", True))

    if lean:
        @mcp.tool(
            name="observe",
            description=(
                "Images (default) attach PNGs; images/files save obs/<capture_id>/{<cam>_rgb.png,<cam>_depth.npy,cameras.json}, "
                "even 160x120..1024x768. Captures auto-include state until first returned unless false (updates obs/state.json); "
                "afterward omit unless include_state=true or delivery=state. "
                "Saved points: capture_id + point_queries {cam:[[x01,y01]]} (optional include_state; omit delivery/camera_names/resolution), "
                "top-left origin, 1-128 total; world XYZ m or null."
            ),
            annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=False, open_world_hint=False),
            structured_output=False,
        )
        async def observe_lean(request: ObserveInput) -> CallToolResult:
            try:
                out = await backend._observe_v3(request)
            except Exception as exc:
                return error_result(f"observe rejected: {exc}")
            result = _v1_tool_result(out.observation, omit_structured_content=True)
            result.content.extend(image_content(frame) for frame in out.frames)
            return result
    elif pilot:
        @mcp.tool(
            name="observe",
            title="Capture RGB-D, read state, or query saved points",
            description=(
                "Capture with delivery='images' (default) or 'files', optionally filtering camera_names "
                "and requesting even resolution=[width, height] between 160×120 and 1024×768. "
                "Both write clean PNGs, metric depth and calibration under obs/call_NNN; only images "
                "attaches PNGs. Use delivery='state' alone for measured state without rendering. "
                "To unproject 1–128 total points from a saved capture, supply only capture_id and "
                "point_queries={'<cam>': [[x01, y01], ...]} (omit delivery/camera_names/resolution; "
                "normalized [0,0] top-left to [1,1] bottom-right), returning points[cam] entries with "
                "pixel_xy, depth_m, and world_pos_m. For dense grids, point clouds, or base-frame "
                "conversion, use control_math.unproject_capture(...) and control_math.world_to_base(...) "
                "directly on obs/call_NNN/. "
                "active_controller is included on the first observe and whenever changed via set_controller "
                "(and stored in obs/latest.json)."
            ),
            annotations=ToolAnnotations(read_only_hint=False, idempotent_hint=False, open_world_hint=False),
            structured_output=False,
        )
        async def observe_pilot(request: ObserveInputLegacyPilot) -> CallToolResult:
            mismatch = _episode_mismatch(backend, request.episode_id or backend.episode_id)
            if mismatch is not None:
                return mismatch
            try:
                out = await backend._observe_pilot(request)
            except Exception as exc:
                return error_result(f"observe rejected: {exc}")
            return _v1_tool_result(out.observation, frames=out.frames, omit_structured_content=omit_image_sc)
    else:
        obs_files_clause = (
            ", and workspace paths for raw RGB .png and metric float32 depth .npy maps"
            if backend.expose_depth_files
            else ""
        )
        state_fields_desc = (
            "q, dq, ee_pos_m, ee_quat_wxyz, ee_vel, actuator_force, world-frame contact wrench, torque saturation"
            if (supports_direct_torque and has_ft_sensor)
            else (
                "q, dq, ee_pos_m, ee_quat_wxyz, ee_vel, actuator_force, torque saturation"
                if supports_direct_torque
                else "q, dq, ee_pos_m, ee_quat_wxyz"
            )
        )
        if has_gripper:
            state_fields_desc += ", gripper_width_m"

        async def observe(
            episode_id: EpisodeId | None = None,
            include_images: Annotated[bool, Field(description="Return RGB image blocks.")] = True,
            camera_names: Annotated[
                CameraNamesList | None,
                Field(description="Optional camera filter; default returns all cameras."),
            ] = None,
            point_queries: Annotated[
                PointQueriesList | None,
                Field(
                    description=(
                        "Optional pixels marked on camera image(s) to unproject via depth + camera "
                        "calibration into 3D world_pos_m & base_pos_m coordinates."
                    ),
                ),
            ] = None,
            coordinate_overlay: Annotated[
                bool,
                Field(
                    description="Draw subtle pixel coordinate rulers and queried crosshairs on returned RGB frames."
                ),
            ] = True,
            include_static: Annotated[
                bool,
                Field(
                    description=(
                        "Re-include static task, max_episode_time_s, robot_workspace, and active_controller "
                        "metadata (automatically true on call 1; pass true after context compaction)."
                    )
                ),
            ] = False,
        ) -> Annotated[CallToolResult, ObservationV1]:
            resolved = episode_id or backend.episode_id
            mismatch = _episode_mismatch(backend, resolved)
            if mismatch is not None:
                return mismatch
            try:
                out = await backend.observe(
                    include_images=include_images,
                    camera_names=camera_names,
                    point_queries=point_queries,
                    coordinate_overlay=coordinate_overlay,
                    include_static=include_static,
                )
            except Exception as exc:
                return error_result(f"observe failed: {type(exc).__name__}: {exc}")
            return _v1_tool_result(
                out.observation,
                frames=out.frames,
                omit_structured_content=omit_image_sc,
            )

        mcp.tool(
            name="observe",
            title="Observe robot, cameras & unproject marked pixels",
            description=(
                f"Read current measured robot state ({state_fields_desc}), RGB images "
                f"(native {img_w}x{img_h}, upscaled 2x to {img_w * 2}x{img_h * 2} PNG when coordinate_overlay=true){obs_files_clause}, "
                "plus static metadata (task, active_controller, camera_frames world-axis hints, image_native_wh, "
                "robot_workspace) included on call 1 or when include_static=true. "
                "Pass point_queries=[{camera, u, v, normalized?, patch_radius_px?, label?}] "
                f"(up to 128 pixels per call, NATIVE 0..{img_w - 1} x 0..{img_h - 1} matching yellow ruler numbers, "
                "NOT 2x PNG coordinates) to get 3D world_pos_m & base_pos_m coordinates immediately; "
                "numbered hollow rings are drawn on the returned image. Does not advance simulation time."
            ),
            annotations=_OBSERVE_ANN,
            structured_output=False if omit_image_sc else None,
        )(observe)

    if backend.can_set_controller:
        if lean:
            sc_desc = (
                "Persistent, zero steps. Custom needs code or code_path with compute_action(obs,goal); "
                "see robot_sdk/controllers.py, obs/state.json. Omitted settings persist"
                + ("; force_target_z_n=null or 0 clears target." if supports_direct_torque and has_ft_sensor else ".")
                + (" Gravity compensation adds bias." if supports_direct_torque else "")
            )
        elif supports_direct_torque:
            ft_ctrl_clause = (
                " With compliance_z=true: XY clip 22 N, Z clip [-24, 28] N (contact [-22, 24] N), "
                "v_pos_max=0.16 m/s, free-air (f_z < 0.5 N) downward -Z speed 0.06 m/s until contact."
                if has_ft_sensor
                else ""
            )
            sc_desc = (
                "Select/tune active 100 Hz controller (zero sim advance). "
                "Modes: 'osc' (null-space q_null/k_null/null_weights"
                + (" + optional force_target_z_n/compliance_z" if has_ft_sensor else "")
                + "), 'ik_pd', 'joint_pd' (7-DoF joint PD), or 'custom'/'custom_torque' "
                "(compute_action(obs, goal) -> {'torque':[7] N*m, 'gripper'?, 'stop'?, 'reason'?} "
                "or legacy compute_torque via code/code_path; obs has ee_jacobian, mass_matrix, "
                "qfrc_bias_nm, wrench_raw_world_n_nm; `import control_math`). "
                "Omitted fields keep prior values (q_null defaults to q_home, k_null=14.0, kd_null=4.0); "
                "pass q_null when switching joint_pd -> osc/ik_pd to keep posture. "
                f"Built-in 'osc' caps f_pos_max=45 N (v_pos_max=0.30 m/s).{ft_ctrl_clause} "
                "See robot/robot_spec.json:osc_builtin_limits & robot_sdk/control_math.py; "
                "use 'joint_pd' or 'custom_torque' for higher force. "
                "Custom code is dry-run validated (fresh live state afterward); invalid code rejected with zero sim advance."
            )
        else:
            supports_joint_drives = hasattr(backend.env, "reset_joint_drives")
            drive_keys_clause = (
                "left_arm_drive/right_arm_drive/left_gripper_drive/right_gripper_drive/gripper_slew_step/"
                if supports_joint_drives
                else ""
            )
            drive_doc_clause = (
                "Optional RoboTwin drive dicts accept stiffness/damping/force_limit (clamped to hardware bounds; "
                "restored to defaults when omitted or on mode='default'); gripper_slew_step is normalized gripper "
                "travel per control tick in [0.001, 0.2]. "
                if supports_joint_drives
                else ""
            )
            sc_desc = (
                "Install/clear a custom closed-loop policy on this joint-target robot (zero sim advance). "
                "Modes: 'default' (built-in tracking) or 'custom' (compute_action(obs, goal) -> dict with "
                f"q_target/left_q/right_q/left_pos/left_quat_wxyz/right_pos/right_quat_wxyz/gripper*/"
                f"{drive_keys_clause}stop/reason/info via code or code_path; `import control_math`, "
                "`import _robotwin_control`, & workspace helpers available). "
                f"{drive_doc_clause}"
                "Import or copy `robot_sdk/_robotwin_control.py` (`compute_robotwin_action(obs, goal)`) into your "
                "workspace and modify it freely; `obs['arms'][side]` provides live `ee_jacobian`, `q_cmd`, "
                "`force_norm_n`, `force_world_n`, `joint_limits_rad`, and `last_ik`. "
                "Dry-run validated; invalid code is rejected with zero simulation advance."
            )

        async def set_controller(
            episode_id: EpisodeId,
            mode: Literal["osc", "ik_pd", "joint_pd", "custom_torque", "custom", "default"],
            **settings: Any,
        ) -> Annotated[CallToolResult, ControllerResult]:
            mismatch = _episode_mismatch(backend, episode_id)
            if mismatch is not None:
                return mismatch
            try:
                req = SetControllerInput(episode_id=episode_id, mode=mode, **settings)
                res = await backend.set_controller(req)
            except (ValueError, CustomControllerError) as exc:
                return error_result(f"set_controller rejected: {exc}")
            except Exception as exc:
                return error_result(f"set_controller failed: {type(exc).__name__}: {exc}")
            if lean:
                summary = res.active_controller
                payload = {"mode": mode}
                if supports_direct_torque:
                    defaults = ControllerParams(q_null=tuple(float(v) for v in backend.env.q_home)).summary_dict()
                    overrides = {
                        key: value for key, value in summary.items()
                        if key in defaults and key not in ("mode", "code_sha256") and value != defaults[key]
                    }
                    if overrides:
                        payload["overrides"] = overrides
                if summary.get("code_sha256"):
                    payload["code_sha256"] = summary["code_sha256"][:8]
                for key in ("max_downward_contact_command_n", "clamp_warning"):
                    if key in summary:
                        payload[key] = summary[key]
                return _v1_tool_result(payload, omit_structured_content=True)
            return _v1_tool_result(res, omit_structured_content=omit_structured_content)

        drop_sc: set[str] = set()
        if not supports_direct_torque:
            mode_ann: Any = Literal["default", "custom"]
            drop_sc |= {
                "kp_pos", "kp_ori", "damping_ratio", "kp_joint", "kd_joint",
                "q_null", "k_null", "kd_null", "null_weights",
                "force_target_z_n", "k_force_z", "compliance_z", "gravity_compensation",
            }
        else:
            mode_ann = (
                Literal["osc", "ik_pd", "joint_pd", "custom", "custom_torque"] if lean
                else Literal["osc", "ik_pd", "joint_pd", "custom_torque", "custom"]
            )
            if not has_ft_sensor:
                drop_sc |= {"force_target_z_n", "k_force_z", "compliance_z"}
        set_controller.__signature__ = _SET_CONTROLLER_SIGNATURE.replace(
            parameters=[
                p.replace(annotation=mode_ann) if p.name == "mode" else p
                for p in _SET_CONTROLLER_SIGNATURE.parameters.values()
                if p.name not in drop_sc
            ]
        )
        mcp.tool(
            name="set_controller",
            title=None if lean else "Configure or install active controller",
            description=sc_desc,
            annotations=_SET_CTRL_ANN,
            structured_output=False if (lean or pilot or omit_structured_content) else None,
        )(_bind_v3_episode(set_controller, backend.episode_id) if lean else set_controller)

    gripper_mode = str(getattr(backend.env, "gripper_mode", "continuous") or "continuous")
    dual_arm = bool(getattr(backend.env, "dual_arm", False))

    async def execute(
        episode_id: EpisodeId,
        ee_poses: EePosesList | None = None,
        q_target: QTargetList | None = None,
        q_waypoints: QWaypointsList | None = None,
        q_waypoints_path: Annotated[
            str | None,
            Field(
                validation_alias=AliasChoices("q_waypoints_path", "trajectory_path"),
                description=ExecuteInput.model_fields["q_waypoints_path"].description,
            ),
        ] = None,
        dual_arm: Annotated[
            DualArmGoal | None,
            Field(description=ExecuteInput.model_fields["dual_arm"].description),
        ] = None,
        custom_goal: dict[str, Any] | None = None,
        gripper: Annotated[
            Literal["open", "close"] | float | None,
            Field(
                description="Optional gripper command ('open', 'close', or opening width in metres) on gripper-equipped robots."
            ),
        ] = None,
        duration_s: Annotated[
            float | None,
            Field(
                ge=MIN_SEGMENT_DURATION_S,
                le=MAX_SEGMENT_DURATION_S,
                description=(
                    "Call-level simulation duration cap (0.01..30.0 s). When omitted, defaults to "
                    "sum(ee_poses[].duration_s) if per-waypoint durations are provided, else 1.5 s."
                ),
            ),
        ] = None,
        stop_conditions: StopConditions | None = None,
        kp_pos: Annotated[
            Vec3JsonList | None,
            Field(description=ExecuteInput.model_fields["kp_pos"].description),
        ] = None,
        kp_ori: Annotated[
            Vec3JsonList | None,
            Field(description=ExecuteInput.model_fields["kp_ori"].description),
        ] = None,
        include_images: bool = True,
        camera_names: Annotated[
            CameraNamesList | None,
            Field(description="Optional camera filter; default returns all cameras."),
        ] = None,
    ) -> Annotated[CallToolResult, ExecuteResult]:
        mismatch = _episode_mismatch(backend, episode_id)
        if mismatch is not None:
            return mismatch
        try:
            req = ExecuteInput(
                episode_id=episode_id,
                ee_poses=ee_poses,
                q_target=q_target,
                q_waypoints=q_waypoints,
                q_waypoints_path=q_waypoints_path,
                dual_arm=dual_arm,
                custom_goal=custom_goal,
                gripper=gripper,
                duration_s=duration_s,
                stop_conditions=stop_conditions,
                kp_pos=kp_pos,
                kp_ori=kp_ori,
                include_images=include_images and not (pilot or lean),
                camera_names=camera_names,
            )
            out = await backend.execute(req)
        except ValueError as exc:
            return error_result(f"execute rejected: {exc}")
        except Exception as exc:
            return error_result(f"execute failed: {type(exc).__name__}: {exc}")
        if lean:
            return _v1_tool_result(
                _v3_execute_payload(out, enforce_sim_time=backend._enforce_sim_time_limit),
                omit_structured_content=True,
            )
        exec_payload: Any = out.result
        if pilot:
            exec_payload = out.result.model_dump(mode="json", exclude_none=True)
            obs_dict = exec_payload.get("observation")
            if isinstance(obs_dict, dict):
                for dup_key in ("schema_version", "elapsed_wall_s", "tool_wall_s", "remaining_wall_s"):
                    if dup_key in exec_payload:
                        obs_dict.pop(dup_key, None)
        return _v1_tool_result(
            exec_payload,
            frames=out.frames,
            omit_structured_content=omit_image_sc,
        )

    if not has_ft_sensor:
        execute.__annotations__["stop_conditions"] = StopConditionsNoFT | None
    supports_joints = bool(
        backend.can_set_controller or getattr(backend, "_supports_joint_targets", lambda: True)()
    )
    supports_ee = bool(getattr(backend, "_supports_ee_pose_targets", lambda: True)())
    lean_supports_joints = lean and supports_joints and (not supports_direct_torque or backend.can_set_controller)
    drop_exec: set[str] = set()
    if pilot or lean:
        drop_exec |= {"include_images", "camera_names"}
    if not dual_arm:
        drop_exec.add("dual_arm")
    if not has_gripper:
        drop_exec.add("gripper")
    if lean:
        if not lean_supports_joints:
            drop_exec |= {"q_target", "q_waypoints"}
            if not supports_ee:
                drop_exec.add("q_waypoints_path")
        if not backend.can_set_controller:
            drop_exec.add("custom_goal")
    elif not supports_joints:
        drop_exec |= {"q_target", "q_waypoints", "q_waypoints_path"}
    if not supports_ee:
        drop_exec.add("ee_poses")
    if not ((lean or backend.can_set_controller) and getattr(backend, "_supports_direct_torque", False)):
        drop_exec |= {"kp_pos", "kp_ori"}
    if drop_exec:
        signature = inspect.signature(execute, eval_str=True)
        execute.__signature__ = signature.replace(
            parameters=[param for param in signature.parameters.values() if param.name not in drop_exec]
        )
    if lean:
        path_desc = (
            " q_waypoints_path accepts .npy/.json joints or .npz ticks." if lean_supports_joints else
            " q_waypoints_path accepts Cartesian .npz ticks." if supports_ee else ""
        )
        arm_targets = []
        if dual_arm:
            arm_targets.append("Use dual_arm.arm for one arm")
            if lean_supports_joints:
                arm_targets.append("full joint vectors concatenate left then right")
            if supports_ee:
                arm_targets.append("ee_poses moves one arm")
        gripper_desc = (
            " Binary gripper: open/close, widths thresholded at 0.04 m." if gripper_mode == "binary"
            else " Optional gripper (m)."
        )
        pose_desc = (
            " World m, rad. Unit wxyz or XYZ Euler, omit to hold at waypoint entry."
            if supports_ee
            else " Joint rad."
        )
        exec_desc = (
            "One motion source or hold."
            + (gripper_desc if has_gripper else "")
            + pose_desc
            + path_desc
            + " Stops do not roll back."
            " Without tolerance_checked, waypoints_completed counts scheduled segments; check state for convergence."
            " State and segment for robot_sdk.read_segment."
            " Timing/guards in robot/robot_spec.json."
            + (" " + "; ".join(arm_targets) + "." if arm_targets else "")
            + (
                " Use set_controller(mode='joint_pd') before joint targets/paths; osc/ik_pd take ee_poses or Cartesian .npz paths."
                if backend.can_set_controller and supports_direct_torque else ""
            )
            + (" kp_pos/kp_ori apply to this OSC call only." if supports_direct_torque else "")
        )
    else:
        exec_gripper_clause = (
            (
                " Optionally pass gripper='open' or 'close' (binary gripper; numeric widths are thresholded at 0.04 m; "
                "can also be called without motion targets to actuate fingers in place)."
                if gripper_mode == "binary"
                else " Optionally pass gripper='open', 'close', or an opening width in metres within robot_spec.json "
                "gripper_width_range_m (can also be called without motion targets to actuate fingers in place)."
            )
            if has_gripper
            else ""
        )
        exec_backend_clause = (
            ""
            if getattr(backend, "_supports_direct_torque", backend.can_set_controller)
            else (
                " (kinematic/PD backend — see robot/robot_spec.json for supported control_modes; "
                "for dual-arm robots use dual_arm={left_pose, right_pose, left_q_target, right_q_target, "
                "left_q_waypoints, right_q_waypoints, gripper_left, gripper_right, arm}; "
                "do not mix competing motion fields; for multi-waypoint single-arm SE(3) paths pass "
                "ee_poses with dual_arm={arm:'left'|'right', gripper_left/gripper_right})."
                if dual_arm
                else " (kinematic/PD backend — see robot/robot_spec.json for supported control_modes)."
            )
        )
        force_stop_clause = (
            f", max_force_n [{MAX_FORCE_RETREAT_GRACE}], min_force_n [contact-loss floor]"
            if has_ft_sensor
            else ""
        )
        joint_target_clause = (
            (
                f"q_target, q_waypoints, structured dual_arm targets, or custom_goal "
                f"(supply joints in full left-then-right order ({arm_dof}-DoF) when dual_arm.arm is omitted/'dual', "
                f"or selected arm's joints for 'left'/'right'; gripper_left/gripper_right command named grippers). "
                if dual_arm
                else f"{arm_dof}-DoF q_target, q_waypoints, or custom_goal. "
            )
            if supports_joints
            else ("structured dual_arm pose targets, or custom_goal. " if dual_arm else "or custom_goal. ")
        )
        pose_inputs = "ee_poses / dual_arm.*_pose" if dual_arm else "ee_poses"
        ee_lead_clause = (
            "world-frame SE(3) ee_poses (when duration_s is omitted it defaults to sum(ee_poses[].duration_s) if set, "
            "else 1.5 s; explicit duration_s must be >= sum(ee_poses[].duration_s)), "
            if supports_ee
            else ""
        )
        ee_ctrl_clause = (
            f"Cartesian poses ({pose_inputs}) run local Cartesian control independently of prior IK calls."
            if supports_ee
            else ""
        )
        joint_inputs = "q_target/q_waypoints (or dual_arm.*_q_target/*_q_waypoints)" if dual_arm else "q_target/q_waypoints"
        joint_tracking_clause = (
            f" {joint_inputs} track joint coords directly; q_waypoints_path loads a workspace .npz "
            "(tick-native, 1-3000 rows, <=2 MiB) or .npy/.json (1-64 rows, <=128 KiB) as the sole motion source."
            if supports_joints
            else ""
        )
        exec_desc = (
            f"Run the {control_hz:g} Hz controller for up to duration_s (0.01..30.0 s) toward {ee_lead_clause}"
            f"{joint_target_clause}"
            f"{ee_ctrl_clause}{joint_tracking_clause}"
            f"{exec_gripper_clause}{exec_backend_clause} "
            f"Optional stop_conditions (pos_tol_m, ori_tol_rad, q_tol_rad{force_stop_clause}); "
            "without an active target tolerance, waypoints_completed counts scheduled segments executed. "
            "Safety stops halt motion WITHOUT rolling back world state. Returns residuals, guard_events, "
            "trace_path (.npz), and dynamic observation."
            + (" Call observe for post-motion camera views." if pilot else "")
        )
    mcp.tool(
        name="execute",
        title=None if lean else "Execute bounded control segment",
        description=exec_desc,
        annotations=_EXECUTE_ANN,
        structured_output=False if (lean or pilot or omit_image_sc) else None,
    )(_bind_v3_episode(execute, backend.episode_id) if lean else execute)

    async def submit(
        episode_id: EpisodeId,
        reason: Annotated[str | None, Field(max_length=1000)] = None,
        feedback: FeedbackList | None = None,
    ) -> Annotated[CallToolResult, SubmitResultV1]:
        mismatch = _episode_mismatch(backend, episode_id)
        if mismatch is not None:
            return mismatch
        try:
            res = await backend.submit(reason=reason, feedback=feedback)
        except Exception as exc:
            return error_result(f"submit failed: {type(exc).__name__}: {exc}")
        if lean:
            return _v1_tool_result({"status": res.status.value}, omit_structured_content=True)
        tool_res = _v1_tool_result(res, omit_structured_content=omit_structured_content)
        tool_res.content.append(
            TextContent(
                type="text",
                text=(
                    "Episode trace is now sealed (done=true); do NOT call further MCP tools "
                    "or bash commands — output your final response immediately."
                ),
            )
        )
        return tool_res

    if lean:
        submit.__annotations__["reason"] = Annotated[str | None, Field(max_length=4000)]

    mcp.tool(
        name="submit",
        title=None if lean else "Submit episode",
        description=(
            "Seal once and end immediately. The offline verifier scores completion." if lean else
            "Call `submit` once when you believe the requested task is complete to seal the trace for the deterministic verifier "
            "(optional feedback recorded to .eta-feedback). Episode trace is now sealed (done=true) once "
            "called; do NOT call further MCP tools or bash commands — output your final response immediately."
        ),
        annotations=_SUBMIT_ANN,
        structured_output=False if (lean or pilot or omit_structured_content) else None,
    )(_bind_v3_episode(submit, backend.episode_id) if lean else submit)

    from .curobo_bridge import register_curobo_mcp_tools

    register_curobo_mcp_tools(
        mcp,
        backend,
        omit_structured_content=lean or omit_structured_content,
        omit_output_schema=bool(lean or pilot or omit_structured_content),
        slim_wire=pilot,
    )

    gripper_max_width_m = min(0.15, backend._resolve_gripper_width_m("open")) if lean and has_gripper else 0.15
    max_ee_poses = 1 if getattr(backend, "profile", None) == "baseline_move_to" else None
    for tool in mcp._tool_manager.list_tools():
        if lean and tool.name.startswith("curobo_"):
            continue
        fn_meta = getattr(tool, "fn_metadata", None)
        if pilot and tool.name == "observe":
            tool.fn_metadata = FuncMetadata(arg_model=_ObservePilotArgs)
            tool.parameters = _ObservePilotArgs.model_json_schema(by_alias=True)
            tool.parameters["title"] = "observe_pilotArguments"
            continue
        if lean and tool.name == "observe":
            tool.fn_metadata = FuncMetadata(arg_model=_ObserveLeanArgs)
            tool.parameters = _v3_core_schema(
                tool.name, _ObserveLeanArgs.model_json_schema(by_alias=True), arm_dof=arm_dof,
            )
            continue
        arg_model = getattr(fn_meta, "arg_model", None) if fn_meta is not None else None
        if arg_model is not None:
            arg_model.model_config["extra"] = "forbid"
            arg_model.model_rebuild(force=True, _types_namespace=tool.fn.__globals__)
            tool.parameters = arg_model.model_json_schema(by_alias=True)
            if lean:
                tool.parameters = _v3_core_schema(
                    tool.name,
                    tool.parameters,
                    arm_dof=arm_dof,
                    gripper_max_width_m=gripper_max_width_m,
                    has_gripper=has_gripper,
                    supports_ee=supports_ee,
                    max_ee_poses=max_ee_poses,
                )
        if tool.name == "set_controller" and fn_meta is not None:
            tool.fn_metadata = _SetControllerFuncMetadata(
                arg_model=fn_meta.arg_model,
                output_schema=fn_meta.output_schema,
                output_model=fn_meta.output_model,
                wrap_output=fn_meta.wrap_output,
            )

    return mcp


def _set_controller_sig_template(
    episode_id: EpisodeId,
    mode: Literal["osc", "ik_pd", "joint_pd", "custom_torque", "custom", "default"],
    kp_pos: Vec3JsonList | None = None,
    kp_ori: Vec3JsonList | None = None,
    damping_ratio: Annotated[float | None, Field(ge=0.05, le=5.0)] = None,
    kp_joint: Joint7JsonList | None = None,
    kd_joint: Joint7JsonList | None = None,
    q_null: Joint7JsonList | None = None,
    k_null: Annotated[float | None, Field(ge=0.0, le=200.0)] = None,
    kd_null: Annotated[float | None, Field(ge=0.0, le=50.0)] = None,
    null_weights: Joint7JsonList | None = None,
    force_target_z_n: Annotated[float | None, Field(ge=0.0, le=60.0)] = None,
    k_force_z: Annotated[float | None, Field(ge=0.0, le=10.0)] = None,
    compliance_z: bool | None = None,
    code: Annotated[str | None, Field(max_length=MAX_CODE_CHARS)] = None,
    code_path: Annotated[str | None, Field(max_length=512)] = None,
    gravity_compensation: Annotated[
        bool | None,
        Field(description=SetControllerInput.model_fields["gravity_compensation"].description),
    ] = None,
) -> Annotated[CallToolResult, ControllerResult]: ...


_SET_CONTROLLER_SIGNATURE = inspect.signature(_set_controller_sig_template, eval_str=True)


class _ObservePilotArgs(ObserveInputLegacyPilot, ArgModelBase):
    model_config = ConfigDict(title="ObserveInputLegacyPilot")

    def model_dump_one_level(self) -> dict[str, Any]:
        # Shape validation has checked explicit nulls. Keep the episode trace's normalized arguments.
        args = {name: value for name, value in super().model_dump_one_level().items() if value is not None}
        if self.capture_id is not None:
            del args["delivery"]
        return {"request": ObserveInputLegacyPilot.model_construct(**args)}


class _ObserveLeanArgs(ObserveInput, ArgModelBase):
    def model_dump_one_level(self) -> dict[str, Any]:
        return {"request": self}


class _SetControllerFuncMetadata(FuncMetadata):
    """Preserve explicit vs omitted optional arguments across FastMCP model dumping."""

    def validate_arguments(self, arguments_to_validate: dict[str, Any]) -> dict[str, Any]:
        arguments_pre_parsed = self.pre_parse_json(arguments_to_validate)
        arguments_parsed_model = self.arg_model.model_validate(arguments_pre_parsed)
        return arguments_parsed_model.model_dump(exclude_unset=True)


class _BearerAuthMiddleware:
    def __init__(self, app: Any, token: str) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            auth = headers.get("authorization") or ""
            expected = f"Bearer {self.token}"
            if not hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8")):
                await Response("Unauthorized", status_code=401)(scope, receive, send)
                return
        await self.app(scope, receive, send)


@asynccontextmanager
async def running_control_v1_http_server(
    backend: ControlV1Backend,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
    path: str = "/mcp",
    omit_structured_content_with_images: bool = False,
    omit_structured_content: bool = False,
) -> AsyncIterator[str]:
    """Run the v1 Streamable HTTP MCP server on loopback and yield its URL."""
    mcp = build_control_v1_server(
        backend,
        omit_structured_content_with_images=omit_structured_content_with_images,
        omit_structured_content=omit_structured_content,
    )
    app = mcp.streamable_http_app(
        streamable_http_path=path,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[f"{host}:*", "127.0.0.1:*", "localhost:*"],
            allowed_origins=[f"http://{host}:*", "http://127.0.0.1:*", "http://localhost:*"],
        ),
        host=host,
        session_idle_timeout=None,
        max_sessions=32,
    )
    if token:
        app.add_middleware(_BearerAuthMiddleware, token=token)

    config = uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=5.0)
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None
    server.capture_signals = contextlib.nullcontext  # type: ignore[method-assign]
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                await task
            await asyncio.sleep(0.02)
        sockets = getattr(server, "servers", [])
        actual_port = int(sockets[0].sockets[0].getsockname()[1]) if sockets else port
        checker_error = getattr(backend, "_current_checker_error", lambda: None)
        owner = asyncio.current_task()
        aborted = False
        async def abort_on_checker_error() -> None:
            nonlocal aborted
            if not server.should_exit and not aborted and owner is not None and checker_error():
                aborted = True
                owner.cancel()
        try:
            config.callback_notify, config.timeout_notify = abort_on_checker_error, 1.0
            yield f"http://{host}:{actual_port}{path}"
        except asyncio.CancelledError:
            if not aborted:
                raise
            if owner is not None and hasattr(owner, "uncancel"):
                owner.uncancel()
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=10.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
