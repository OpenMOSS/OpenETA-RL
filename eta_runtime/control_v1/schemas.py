"""Strict Pydantic v2 wire schemas for the 4-tool ETA closed-loop control MCP profile (v1).

Four orthogonal model-facing tools:
  1. ``observe``        — read dynamic measurements + RGB/depth calibration & workspace paths
  2. ``set_controller`` — select/configure IK+PD, OSC, Joint PD, or validated custom torque code
  3. ``execute``        — run bounded short-horizon segment toward numeric SE(3) / joint / custom goal
  4. ``submit``         — end episode cleanly and invoke offline deterministic verifier

Preserves ``eta_runtime/mcp`` v0 completely untouched; exports ``SCHEMA_VERSION`` and
canonical ``schema_hash()`` for reproducibility manifests.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, AliasChoices, BaseModel, BeforeValidator, ConfigDict, Field, SerializeAsAny, field_validator, model_validator

from . import SCHEMA_VERSION, _DUAL_MOTION_FIELDS


def _sanitize_negative_zero(value: Any) -> Any:
    """Recursively normalize ``-0.0`` floats and replace non-finite floats with ``None`` for strict JSON."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return 0.0 if value == 0.0 else value
    if isinstance(value, list):
        return [_sanitize_negative_zero(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_negative_zero(item) for item in value]
    if isinstance(value, dict):
        return {k: _sanitize_negative_zero(v) for k, v in value.items()}
    return value


def _coerce_json_list(v: Any) -> Any:
    """Coerce JSON-encoded array strings into Python lists without altering JSON schemas."""
    if isinstance(v, str):
        s = v.lstrip()
        lead = len(v) - len(s)
        if s.startswith("["):
            try:
                return json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON array at character {lead + exc.pos + 1}: {exc.msg}") from exc
            except (ValueError, RecursionError):
                return v
    return v


_JsonList = BeforeValidator(_coerce_json_list)


def _coerce_json_dict(v: Any) -> Any:
    """Coerce JSON-encoded object strings into Python dicts without altering JSON schemas."""
    if isinstance(v, str):
        s = v.lstrip()
        lead = len(v) - len(s)
        if s.startswith("{"):
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON object at character {lead + exc.pos + 1}: {exc.msg}") from exc
            except (ValueError, RecursionError):
                return v
            if isinstance(parsed, dict):
                return parsed
    return v


_JsonDict = BeforeValidator(_coerce_json_dict)

CUROBO_MCP_COLLISION_SCOPE = (
    "Collision checks cover self-collision, any automatic support surfaces or passive arm modeled by the backend, "
    "and caller-supplied obstacle cuboids; other scene geometry must be supplied in obstacles_world "
    "(do not include the target grasp/contact object itself)."
)

EPISODE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
MAX_WAYPOINTS = 64
MAX_Q_WAYPOINTS = 64
MAX_TICK_TRAJ_ROWS = 3000
MAX_SEGMENT_DURATION_S = 30.0
MIN_SEGMENT_DURATION_S = 0.01
MAX_CODE_CHARS = 32768

EpisodeId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=128,
        pattern=EPISODE_ID_PATTERN,
        description="Opaque episode handle returned by observe.",
    ),
]
CameraNamesList = Annotated[list[str], Field(max_length=6), _JsonList]
Vec3JsonList = Annotated[list[float], Field(min_length=3, max_length=3), _JsonList]
Joint7JsonList = Annotated[list[float], Field(min_length=7, max_length=7), _JsonList]
DualArmQTargetList = Annotated[list[float], Field(min_length=1, max_length=16), _JsonList]
QTargetList = Annotated[list[float], Field(min_length=1, max_length=32), _JsonList]
QWaypointsList = Annotated[
    list[Annotated[list[float], _JsonList]],
    Field(min_length=1, max_length=MAX_Q_WAYPOINTS),
    _JsonList,
]
FeedbackList = Annotated[list[str], Field(max_length=16), _JsonList]


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        allow_inf_nan=False,
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_json_string(cls, value: Any) -> Any:
        """Accept JSON-encoded object strings produced by chat-template $ref serialization."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    pass
        return value


class SubmitStatusV1(str, Enum):
    SUBMITTED = "submitted"
    ALREADY_SUBMITTED = "already_submitted"


# --- Tool 1: observe -------------------------------------------------------


class PixelPointQuery(_StrictModel):
    """Mark a pixel on a camera image to unproject it into 3D world & robot-base coordinates."""

    camera: str = Field(
        min_length=1,
        max_length=64,
        description="Camera name, e.g. 'frontview' or 'sideview'.",
    )
    u: float = Field(
        ge=0.0,
        description=(
            "Horizontal coordinate in NATIVE image pixels [0, width-1] (read directly from "
            "the yellow border ruler numbers, NOT 2x display pixels), or [0, 1] when normalized=true."
        ),
    )
    v: float = Field(
        ge=0.0,
        description=(
            "Vertical coordinate in NATIVE image pixels [0, height-1] (read directly from "
            "the yellow border ruler numbers, NOT 2x display pixels), or [0, 1] when normalized=true."
        ),
    )
    normalized: bool = Field(
        default=False,
        description="If true, interpret (u, v) in [0, 1] relative to image (width, height).",
    )
    patch_radius_px: int = Field(
        default=1,
        ge=0,
        le=8,
        description="Half-window radius (px) for median depth smoothing (0 = single pixel, 1 = 3x3 median).",
    )
    label: str | None = Field(
        default=None,
        max_length=64,
        description="Optional tag (e.g. 'blue_patch', 'red_barrier_top', 'yellow_beam') echoed in results and drawn on the image.",
    )


class UnprojectedPoint(_StrictModel):
    """3D coordinates unprojected from a marked camera pixel using metric depth & camera calibration."""

    index: int = Field(default=0, ge=0, description="0-based query index matching the marker number on the image.")
    label: str | None = None
    camera: str
    u_px: int
    v_px: int
    depth_m: float | None = None
    rgb: list[int] | None = Field(default=None, description="uint8 [R, G, B] pixel color at (u_px, v_px).")
    world_pos_m: list[float] | None = Field(default=None, description="[x, y, z] in world frame (m).")
    base_pos_m: list[float] | None = Field(default=None, description="[x, y, z] in robot base frame (m).")
    left_base_pos_m: list[float] | None = Field(
        default=None, description="[x, y, z] in left arm base frame (m) for dual-arm robots."
    )
    right_base_pos_m: list[float] | None = Field(
        default=None, description="[x, y, z] in right arm base frame (m) for dual-arm robots."
    )
    valid: bool = True
    note: str | None = None


PointQueriesList = Annotated[list[PixelPointQuery], Field(max_length=128), _JsonList]


class ObserveInputV1(_StrictModel):
    episode_id: EpisodeId | None = None
    include_images: bool = Field(
        default=True,
        description="Whether to render and attach RGB camera image(s) (default true).",
    )
    camera_names: CameraNamesList | None = Field(
        default=None,
        description="Optional subset of camera names to render; omitting renders all available cameras.",
    )
    point_queries: PointQueriesList | None = Field(
        default=None,
        description=(
            "Optional pixels marked on the camera image(s) to convert via metric depth and "
            "camera calibration into 3D world_pos_m and base_pos_m coordinates."
        ),
    )
    coordinate_overlay: bool = Field(
        default=True,
        description=(
            "Overlay subtle pixel coordinate rulers and any queried point crosshairs onto "
            "returned RGB images (raw files saved in .eta-obs/ remain unannotated)."
        ),
    )
    include_static: bool = Field(
        default=False,
        description=(
            "Include static task, max_episode_time_s, robot_workspace, and active_controller metadata "
            "(automatically true on the first observe call; set true to recover after context compaction)."
        ),
    )


def _validate_capture_resolution(value: list[int]) -> tuple[int, int]:
    w, h = value
    if not (160 <= w <= 1024 and 120 <= h <= 768):
        raise ValueError("resolution requires width in [160, 1024] and height in [120, 768]")
    return w, h


CaptureId = Annotated[str, Field(pattern=r"^call_[0-9]{3,20}$")]
CaptureDelivery = Literal["images", "files", "state"]
CaptureResolution = Annotated[
    list[Annotated[int, Field(strict=True, ge=120, le=1024, multiple_of=2)]],
    Field(min_length=2, max_length=2), _JsonList, AfterValidator(_validate_capture_resolution), SerializeAsAny(),
]


NormalizedXY = Annotated[
    list[Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]],
    Field(min_length=2, max_length=2),
    _JsonList,
    AfterValidator(tuple),
    SerializeAsAny(),
]
CameraPointList = Annotated[list[NormalizedXY], Field(min_length=1, max_length=128), _JsonList]


def _validate_capture_point_queries(
    value: dict[str, list[tuple[float, float]]],
) -> dict[str, list[tuple[float, float]]]:
    if not value:
        raise ValueError("point_queries must contain at least 1 camera")
    total = 0
    for cam, pts in value.items():
        if not isinstance(cam, str) or not cam.strip():
            raise ValueError("point_queries camera key must be a non-empty string")
        if len(cam) > 64:
            raise ValueError(f"point_queries camera key {cam!r} exceeds 64 characters")
        if not pts:
            raise ValueError(f"point_queries[{cam!r}] must contain at least 1 point")
        for x01, y01 in pts:
            if not (math.isfinite(x01) and math.isfinite(y01) and 0.0 <= x01 <= 1.0 and 0.0 <= y01 <= 1.0):
                raise ValueError(f"point_queries[{cam!r}] coordinates must be finite in [0.0, 1.0]")
        total += len(pts)
    if total < 1 or total > 128:
        raise ValueError(f"point_queries total points across all cameras must be in 1..128 (got {total})")
    return value


CapturePointQueries = Annotated[
    dict[str, CameraPointList],
    Field(min_length=1),
    _JsonDict,
    AfterValidator(_validate_capture_point_queries),
]


class ObserveInputLegacyPilot(_StrictModel):
    episode_id: EpisodeId | None = None
    delivery: CaptureDelivery = Field(
        default="images",
        description="Observation delivery mode: 'images' (inline PNGs + files), 'files' (files only), or 'state' (proprioception only).",
    )
    camera_names: CameraNamesList | None = Field(
        default=None,
        description="Optional subset of camera names to render (disallowed with delivery='state' or point_queries).",
    )
    resolution: CaptureResolution | None = Field(
        default=None,
        description="Optional [width, height] capture resolution in [160..1024] x [120..768] (even integers).",
    )
    capture_id: CaptureId | None = Field(
        default=None,
        description="Prior capture identifier (e.g. 'call_001') to query with point_queries.",
    )
    point_queries: CapturePointQueries | None = Field(
        default=None,
        description=(
            "Camera-keyed normalized [0, 1] pixel queries against capture_id: "
            "{'<cam>': [[x01, y01], ...]} (1–128 total points), returning 3D world_pos_m."
        ),
    )

    @model_validator(mode="after")
    def _check_shape(self) -> "ObserveInputLegacyPilot":
        fields = self.model_fields_set
        if fields & {"capture_id", "point_queries"}:
            if self.capture_id is None or self.point_queries is None:
                raise ValueError("point queries require both capture_id and point_queries")
            if (fields & {"camera_names", "resolution"}) or ("delivery" in fields and self.delivery != "state"):
                raise ValueError(
                    "point queries cannot include delivery='images'/'files', camera_names, or resolution"
                )
        elif self.delivery == "state" and fields & {"camera_names", "resolution"}:
            raise ValueError("delivery='state' cannot include camera_names or resolution")
        return self


class ObserveInput(_StrictModel):
    delivery: CaptureDelivery = "images"
    include_state: bool = False
    camera_names: CameraNamesList | None = Field(default=None, min_length=1)
    resolution: CaptureResolution | None = None
    capture_id: CaptureId | None = None
    point_queries: CapturePointQueries | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> "ObserveInput":
        fields = self.model_fields_set
        if fields & {"capture_id", "point_queries"}:
            if self.capture_id is not None and self.point_queries is None:
                raise ValueError(
                    "capture_id is only for querying a prior capture with point_queries; "
                    "omit capture_id when taking a new capture (call_NNN is auto-assigned)"
                )
            if self.capture_id is None or self.point_queries is None:
                raise ValueError("point queries require both capture_id and point_queries")
            # Ignore harmless redundant capture fields when intent is unambiguous point unprojection.
            self.camera_names = None
            self.resolution = None
        elif self.delivery == "state":
            # Ignore harmless redundant camera/resolution fields when only proprioception is requested.
            self.camera_names = None
            self.resolution = None
        return self


class CameraFiles(_StrictModel):
    rgb_path: str = Field(description="Workspace path to uint8 RGB PNG frame.")
    depth_path: str = Field(description="Workspace path to float32 metric depth .npy (metres).")
    width: int
    height: int
    rendered_width_px: int | None = None
    rendered_height_px: int | None = None


class ObservationV1(_StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION)
    episode_id: str
    task: str | None = Field(default=None, description="Task description (included on initial observe or include_static=True).")
    step: int = Field(ge=0)
    sim_time_s: float = Field(ge=0.0)
    elapsed_wall_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Wall-clock seconds elapsed since episode backend initialization.",
    )
    tool_wall_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Wall-clock seconds spent inside this observe call (simulation/rendering only; excludes model inference latency).",
    )
    remaining_wall_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Wall-clock seconds left before timeout_s (if configured), counted from backend initialization. Motion stops at done=True, and submit remains available.",
    )
    max_episode_time_s: float | None = Field(default=None, gt=0.0, description="Episode sim-time cap (initial observe or include_static=True).")
    done: bool = False
    state: dict[str, Any] = Field(
        description=(
            "Measured dynamic robot state: q, dq, ee_pos_m, ee_quat_wxyz (plus gripper_width_m when has_gripper, "
            "and exact robot-only FK gripper_world_bounds when CAD pad/palm geometry is declared in robot_spec.json; "
            "direct-torque envs with live F/T sensors also include ee_vel_m_rad_s, actuator_force_nm, "
            "wrench_world_n_nm, force_norm_n, torque_saturation_ratio; kinematic envs omit torque/wrench keys; "
            "includes cumulative robot-sensor episode_safety counters)."
        )
    )
    active_controller: dict[str, Any] | None = Field(
        default=None,
        description="Active controller configuration (included on call 1 or when include_static=True; omitted on subsequent observe calls and execute).",
    )
    camera_names: list[str] = Field(default_factory=list)
    image_native_wh: list[int] | None = Field(
        default=None,
        description=(
            "Native camera resolution [width, height] in pixels used by point_queries "
            "(included on call 1 or when include_static=True)."
        ),
    )
    display_scale: int | None = Field(
        default=None,
        description=(
            "Upscale factor applied to returned RGB PNGs (e.g. 2 on observe with coordinate_overlay=True -> "
            "2*W x 2*H PNG; 1 on execute). Always pass native pixels [0..W-1] x [0..H-1] matching yellow ruler numbers to point_queries."
        ),
    )
    rendered_width_px: int | None = Field(
        default=None,
        description="Pixel width of returned RGB PNG images (native_w * display_scale).",
    )
    rendered_height_px: int | None = Field(
        default=None,
        description="Pixel height of returned RGB PNG images (native_h * display_scale).",
    )
    camera_frames: dict[str, dict[str, Any]] | None = Field(
        default=None,
        description=(
            "Compact per-camera world-frame axis summary derived from T_c2w columns "
            "(pos_world_m, right_u_world, down_v_world, forward_depth_world, native_wh, fixed_in_episode, axis_hint). "
            "Included on call 1 or when include_static=True."
        ),
    )
    camera_files: dict[str, CameraFiles] | None = Field(
        default=None,
        description="Optional workspace RGB .png and float32 depth .npy paths (only when expose_depth_files=true).",
    )
    point_results: list[UnprojectedPoint] | None = Field(
        default=None,
        description="3D world_pos_m and base_pos_m coordinates for each requested point_queries pixel.",
    )
    robot_workspace: dict[str, str] | None = Field(
        default=None,
        description="Workspace paths to robot-only MJCF/URDF, cuRobo YAML, and static spec JSON (included on call 1 or when include_static=True).",
    )


# --- Tool 2: set_controller ------------------------------------------------


class SetControllerInput(_StrictModel):
    episode_id: EpisodeId
    mode: Literal["osc", "ik_pd", "joint_pd", "custom_torque", "custom", "default"] = Field(
        description=(
            "Controller family: on direct-torque robots: 'osc' (dynamic-consistent operational-space control + "
            "null-space + optional Z force control; built-in caps f_pos_max=45 N, v_pos_max=0.30 m/s, or "
            "XY<=22 N / Z in [-24,28] N when compliance_z=true — see robot_spec.json:osc_builtin_limits & "
            "robot_sdk/control_math.py), 'ik_pd' (null-space IK + joint PD + optional Z force compliance), "
            "'joint_pd' (direct 7-DoF joint PD, no OSC task-space force clip), or 'custom' / 'custom_torque' "
            "(model-authored Python compute_action(obs, goal) -> dict or legacy compute_torque(obs, goal) -> "
            "torque[7] in N*m; can call control_math.osc_torque(..., f_pos_max=None)). "
            "On joint-target robots (e.g. RoboTwin): 'default' (built-in kinematic/joint-target tracking) or "
            "'custom' (model-authored Python compute_action(obs, goal) returning joint/pose/gripper targets or stop=True)."
        )
    )
    kp_pos: Vec3JsonList | None = Field(default=None, description="Task-space position stiffness [kx, ky, kz] in N/m (each in [0, 1500]) for 'osc'; omitting preserves current value (initial [360, 360, 360]).")
    kp_ori: Vec3JsonList | None = Field(default=None, description="Task-space orientation stiffness [krx, kry, krz] in N*m/rad (each in [0, 600]) for 'osc'; omitting preserves current value (initial [140, 140, 140]).")
    damping_ratio: float | None = Field(default=None, ge=0.05, le=5.0, description="OSC critical damping ratio zeta in [0.05, 5.0]; omitting preserves current value (initial 1.0).")
    kp_joint: Joint7JsonList | None = Field(default=None, description="7-DoF joint proportional gains (N*m/rad, each in [0, 1000]) for 'ik_pd'/'joint_pd'; omitting preserves current value.")
    kd_joint: Joint7JsonList | None = Field(default=None, description="7-DoF joint derivative gains (N*m*s/rad, each in [0, 200]) for 'ik_pd'/'joint_pd'; omitting preserves current value.")
    q_null: Joint7JsonList | None = Field(
        default=None,
        description=(
            "Preferred 7-DoF null-space posture (rad) for 'osc' or 'ik_pd'. Persists across "
            "set_controller calls (starts at q_home until explicitly updated; when switching from "
            "joint_pd to osc/ik_pd after moving the arm posture, pass q_null=<current_q> if you "
            "want the null-space to hold that posture instead of pulling toward the prior q_null). "
            "Defaults to q_home (k_null=14.0, kd_null=4.0) until overridden via set_controller."
        ),
    )
    k_null: float | None = Field(default=None, ge=0.0, le=200.0, description="Null-space posture stiffness gain in [0, 200] for 'osc'/'ik_pd'; omitting preserves current value (initial 14.0).")
    kd_null: float | None = Field(default=None, ge=0.0, le=50.0, description="Null-space velocity damping gain in [0, 50] for 'osc'; omitting preserves current value (initial 4.0).")
    null_weights: Joint7JsonList | None = Field(
        default=None,
        description="Per-joint weights [w1..w7] >= 0 for null-space posture (e.g. [2,0,1,0,0,0,0] biases shoulder/elbow swivel without fighting wrist).",
    )
    force_target_z_n: float | None = Field(
        default=None,
        ge=0.0,
        le=60.0,
        description="Desired upward normal contact force magnitude (N) for hybrid Z force control; null or <= 0 disables (omitting preserves current value).",
    )
    k_force_z: float | None = Field(default=None, ge=0.0, le=10.0, description="Proportional Z contact-force feedback gain in [0, 10] when force_target_z_n is set; omitting preserves current value (initial 0.8).")
    compliance_z: bool | None = Field(
        default=None,
        description=(
            "When true in 'osc', clips XY force to +/-22 N, Z force to [-24, 28] N (contact [-22, 24] N), "
            "and v_pos_max to 0.16 m/s; with force_target_z_n set, replaces stiff Z position servo with "
            "compliant force control and free-air (f_z < 0.5 N) downward -Z speed is capped at 0.06 m/s until contact (f_z >= 0.5 N)."
        ),
    )
    code: str | None = Field(
        default=None,
        max_length=MAX_CODE_CHARS,
        description="Inline Python source defining compute_action(obs, goal) (or legacy compute_torque(obs, goal)) for mode='custom'/'custom_torque'.",
    )
    code_path: str | None = Field(
        default=None,
        max_length=512,
        description="Relative workspace path to a Python file defining compute_action(obs, goal) (or legacy compute_torque(obs, goal)) for mode='custom'/'custom_torque'.",
    )
    gravity_compensation: bool | None = Field(
        default=None,
        description=(
            "If true in direct-torque custom mode, runner adds MuJoCo qfrc_bias (gravity+Coriolis) "
            "to returned torques (set false when calling control_math.osc_torque / joint_pd_torque with bias; "
            "omitting preserves current value, initially true)."
        ),
    )

    @model_validator(mode="after")
    def _validate_mode_fields(self) -> "SetControllerInput":
        if self.mode in ("custom_torque", "custom"):
            if bool(self.code) == bool(self.code_path):
                raise ValueError(
                    f"{self.mode} requires exactly one of 'code' or 'code_path'"
                )
        else:
            if self.code is not None or self.code_path is not None:
                raise ValueError("'code'/'code_path' are only valid when mode='custom' or 'custom_torque'")
        if self.kp_pos is not None and any(v < 0 or v > 1500 for v in self.kp_pos):
            raise ValueError("kp_pos entries must be in [0, 1500]")
        if self.kp_ori is not None and any(v < 0 or v > 600 for v in self.kp_ori):
            raise ValueError("kp_ori entries must be in [0, 600]")
        if self.kp_joint is not None and any(v < 0 or v > 1000 for v in self.kp_joint):
            raise ValueError("kp_joint entries must be in [0, 1000]")
        if self.kd_joint is not None and any(v < 0 or v > 200 for v in self.kd_joint):
            raise ValueError("kd_joint entries must be in [0, 200]")
        if self.null_weights is not None and any(v < 0 or v > 10 for v in self.null_weights):
            raise ValueError("null_weights entries must be in [0, 10]")
        return self


class ControllerResult(_StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION)
    episode_id: str
    installed: bool
    active_controller: dict[str, Any]
    sim_time_s: float = Field(description="Simulation clock (unchanged by set_controller).")


# --- Tool 3: execute -------------------------------------------------------


def validate_unit_quat_wxyz(quat_wxyz: list[float] | None) -> None:
    """Auto-normalize near-unit quaternions (norm in [0.85, 1.15]) and fail fast on grossly non-unit ones."""
    if quat_wxyz is None:
        return
    if not all(math.isfinite(float(v)) for v in quat_wxyz):
        raise ValueError(f"quat_wxyz must be a unit quaternion with finite entries (got {quat_wxyz})")
    norm = math.hypot(*quat_wxyz)
    if not (0.85 <= norm <= 1.15):
        raise ValueError(
            f"quat_wxyz must be a unit quaternion (norm within [0.85, 1.15], got {norm:.4f} for {quat_wxyz})"
        )
    if abs(norm - 1.0) > 1e-6:
        quat_wxyz[:] = [float(v) / norm for v in quat_wxyz]


class PoseTarget(_StrictModel):
    """Explicit numeric world-frame SE(3) target pose for the end-effector."""

    pos: Annotated[list[float], _JsonList] = Field(
        min_length=3,
        max_length=3,
        description="World-frame target position [x, y, z] in metres.",
    )
    quat_wxyz: Annotated[list[float], Field(min_length=4, max_length=4), _JsonList] | None = Field(
        default=None,
        description=(
            "Optional world-frame target unit quaternion [w, x, y, z]. "
            "Omitting both quat_wxyz and euler_xyz in PoseTarget holds current EE orientation. "
            "At q_home on ObstacleWipe, the wiper pad is already flat-downward (-Z) at "
            "quat_wxyz ≈ [0, 0.7071, 0.7071, 0]; [0, 1, 0, 0] is also flat-downward rotated 90° about world Z."
        ),
    )
    euler_xyz: Vec3JsonList | None = Field(
        default=None,
        description="Optional world-frame XYZ Euler angles (rad); mutually exclusive with quat_wxyz.",
    )
    duration_s: float | None = Field(
        default=None,
        ge=MIN_SEGMENT_DURATION_S,
        le=MAX_SEGMENT_DURATION_S,
        description="Optional per-waypoint maximum duration (s); defaults to splitting call duration_s.",
    )

    @model_validator(mode="after")
    def _check_orientation(self) -> "PoseTarget":
        if self.quat_wxyz is not None and self.euler_xyz is not None:
            raise ValueError("specify at most one of 'quat_wxyz' or 'euler_xyz'")
        validate_unit_quat_wxyz(self.quat_wxyz)
        return self


class StopConditionsNoFT(_StrictModel):
    """Agent-chosen early-return conditions for robots without a wrist force/torque sensor."""

    pos_tol_m: float | None = Field(default=None, ge=0.0001, le=0.20)
    ori_tol_rad: float | None = Field(default=None, ge=0.001, le=1.5)
    q_tol_rad: float | None = Field(default=None, ge=0.0005, le=1.0)


MAX_FORCE_RETREAT_GRACE = (
    "If force is already >= max_force_n at segment start, a one-shot retreat grace suppresses the "
    "stop for up to 8 steps while force stays <= 110% of the starting force plus 2 N "
    "(re-arms once force drops below max_force_n, or < 2.5 N when omitted)."
)


class StopConditions(StopConditionsNoFT):
    """Agent-chosen early-return conditions (measurement thresholds, not verdicts)."""

    max_force_n: float | None = Field(
        default=None,
        ge=0.5,
        le=120.0,
        description=(
            "Return control early when measured EE force norm >= max_force_n (up to 120 N). "
            "When <= 0.8 * runner_force_guard_n in 'osc'/'ik_pd', caps EE probe speed to 0.05 m/s. "
            + MAX_FORCE_RETREAT_GRACE
        ),
    )
    min_force_n: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description=(
            "Return control early if measured EE force norm drops below min_force_n after contact arms "
            "(arms once force >= max(2.5, min_force_n + 0.5) N for 2 consecutive steps or at segment start)."
        ),
    )


class DualArmGoal(_StrictModel):
    """Structured bimanual target for dual-arm robots (e.g. ALOHA-AgileX / DualPanda)."""

    arm: Literal["left", "right", "dual"] | None = Field(
        default=None,
        description="Target arm selector: 'left', 'right', or 'dual'.",
    )
    left_pose: PoseTarget | None = Field(
        default=None,
        description="World-frame SE(3) target pose for the left arm.",
    )
    right_pose: PoseTarget | None = Field(
        default=None,
        description="World-frame SE(3) target pose for the right arm.",
    )
    left_q_target: DualArmQTargetList | None = Field(
        default=None,
        description="Optional joint target (rad) for the left arm.",
    )
    right_q_target: DualArmQTargetList | None = Field(
        default=None,
        description="Optional joint target (rad) for the right arm.",
    )
    left_q_waypoints: QWaypointsList | None = Field(
        default=None,
        description=(
            "Optional ordered joint-space trajectory waypoints (rad) for the left arm "
            "(e.g. 6-DoF q_waypoints from curobo_plan_motion(arm='left')), smoothly interpolated across duration_s."
        ),
    )
    right_q_waypoints: QWaypointsList | None = Field(
        default=None,
        description=(
            "Optional ordered joint-space trajectory waypoints (rad) for the right arm "
            "(e.g. 6-DoF q_waypoints from curobo_plan_motion(arm='right')), smoothly interpolated across duration_s."
        ),
    )
    gripper_left: Literal["open", "close"] | float | None = Field(
        default=None,
        description="Optional left gripper command ('open', 'close', or opening width in metres).",
    )
    gripper_right: Literal["open", "close"] | float | None = Field(
        default=None,
        description="Optional right gripper command ('open', 'close', or opening width in metres).",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_nested_q_waypoints_path(cls, data: Any) -> Any:
        coerced = cls._coerce_json_string(data)
        if isinstance(coerced, Mapping) and any(
            k in coerced for k in ("q_waypoints_path", "left_q_waypoints_path", "right_q_waypoints_path")
        ):
            raise ValueError(
                "pass 'q_waypoints_path' at top-level execute(...) paired with "
                "dual_arm={'arm': 'left'|'right'} for single-arm plans "
                "(or 'dual'/omitted for full bimanual plans), not inside dual_arm"
            )
        return coerced

    @model_validator(mode="after")
    def _check_dual_goal_non_empty(self) -> "DualArmGoal":
        for side, val in (("gripper_left", self.gripper_left), ("gripper_right", self.gripper_right)):
            if isinstance(val, (int, float)) and not (0.0 <= float(val) <= 0.15):
                raise ValueError(f"{side} numeric width must be in [0.0, 0.15] m, got {val}")
        if self.left_q_target is not None and self.left_q_waypoints is not None:
            raise ValueError("specify at most one of 'left_q_target' or 'left_q_waypoints'")
        if self.right_q_target is not None and self.right_q_waypoints is not None:
            raise ValueError("specify at most one of 'right_q_target' or 'right_q_waypoints'")
        if self.left_pose is not None and (
            self.left_q_target is not None or self.left_q_waypoints is not None
        ):
            raise ValueError(
                "specify at most one motion mode for left arm: 'left_pose' or 'left_q_target'/'left_q_waypoints'"
            )
        if self.right_pose is not None and (
            self.right_q_target is not None or self.right_q_waypoints is not None
        ):
            raise ValueError(
                "specify at most one motion mode for right arm: 'right_pose' or 'right_q_target'/'right_q_waypoints'"
            )
        for field_name, wps in (
            ("left_q_waypoints", self.left_q_waypoints),
            ("right_q_waypoints", self.right_q_waypoints),
        ):
            if wps is not None:
                expected_len = len(wps[0])
                if not (1 <= expected_len <= 16):
                    raise ValueError(f"{field_name}[0] must have length in [1, 16], got {expected_len}")
                for idx, wp in enumerate(wps):
                    if len(wp) != expected_len:
                        raise ValueError(
                            f"{field_name}[{idx}] must have length {expected_len}, got {len(wp)}"
                        )
        if (
            self.arm not in ("left", "right", "dual")
            and all(getattr(self, f) is None for f in _DUAL_MOTION_FIELDS)
            and self.gripper_left is None
            and self.gripper_right is None
        ):
            raise ValueError(
                "dual_arm requires at least one of 'left_pose', 'right_pose', "
                "'left_q_target', 'right_q_target', 'left_q_waypoints', 'right_q_waypoints', "
                "'gripper_left', 'gripper_right', or 'arm' ('left'/'right'/'dual')"
            )
        return self


EePosesList = Annotated[list[PoseTarget], Field(min_length=1, max_length=MAX_WAYPOINTS), _JsonList]


class ExecuteInput(_StrictModel):
    episode_id: EpisodeId
    ee_poses: EePosesList | None = Field(
        default=None,
        description="1-64 ordered world-frame SE(3) target poses (for 'osc', 'ik_pd', or 'custom_torque').",
    )
    q_target: QTargetList | None = Field(
        default=None,
        description="Single target joint angles in radians (length must match robot arm DoF from robot_spec.json).",
    )
    q_waypoints: QWaypointsList | None = Field(
        default=None,
        description=(
            "Ordered joint-space trajectory waypoints (rad), smoothly interpolated across duration_s "
            "(each waypoint length must match robot arm DoF from robot_spec.json)."
        ),
    )
    q_waypoints_path: str | None = Field(
        default=None,
        validation_alias=AliasChoices("q_waypoints_path", "trajectory_path"),
        description=(
            "Workspace-relative .npz, .npy, or .json trajectory (alias: trajectory_path). "
            ".npy/.json accept 1..64 joint rows (up to 128 KiB); tick-native .npz accepts 1..3000 rows "
            "(up to 2 MiB) with either 'q' (joint angles) OR Cartesian 'ee_pos' ([T,3]) + optional "
            "'ee_quat_wxyz' ([T,4]), plus optional 'dt_s'/'timestamps_s' and per-tick "
            "'gripper'/'gripper_left'/'gripper_right' bypassing arc-length warp, 85% ramp, and duration floor."
            " Top-level only (never inside dual_arm); for dual-arm robots pair single-arm plans with "
            "dual_arm={'arm': 'left'|'right'} (or 'dual'/omitted for full bimanual plans)."
        ),
    )
    dual_arm: DualArmGoal | None = Field(
        default=None,
        description=(
            "Optional structured bimanual target (left_pose/right_pose, left_q_target/right_q_target, "
            "left_q_waypoints/right_q_waypoints, gripper_left/gripper_right, arm) for dual-arm robots; "
            "keep q_waypoints_path at top-level with dual_arm.arm."
        ),
    )
    custom_goal: dict[str, Any] | None = Field(
        default=None,
        description="Optional numeric goal dict passed to custom_torque's compute_torque(obs, goal) or dual-arm execution.",
    )
    gripper: Literal["open", "close"] | float | None = Field(
        default=None,
        description=(
            "Optional parallel-jaw gripper command (on gripper-equipped robots): 'open', 'close', "
            "or explicit opening width in metres (clamped to robot_spec.json gripper_width_range_m, "
            "or thresholded at 0.04 m on binary grippers). Omit (null) to keep current gripper width."
        ),
    )
    duration_s: float | None = Field(
        default=None,
        ge=MIN_SEGMENT_DURATION_S,
        le=MAX_SEGMENT_DURATION_S,
        description=(
            "Call-level simulation duration cap (0.01..30.0 s). When omitted, defaults to "
            "sum(ee_poses[].duration_s) if ee_poses specifies per-waypoint durations (else 1.5 s). "
            "When explicitly supplied, sum(ee_poses[].duration_s) must be <= duration_s (larger sums are rejected). "
            "(Note: non-tick-native joint-waypoint calls without active stop_conditions enforce a physical joint-speed floor up to 8.0 s / remaining episode time.)"
            " Direct-torque safety braking can add up to 6 steps within remaining episode time."
        ),
    )
    stop_conditions: StopConditions | None = Field(
        default=None,
        description="Optional early-return thresholds (tolerance reached or force threshold crossed).",
    )
    kp_pos: Vec3JsonList | None = Field(
        default=None,
        description=(
            "Optional per-call OSC position stiffness [kx, ky, kz] in N/m (each in [0, 1500]); "
            "reverts to the active controller's kp_pos after this call. Contact force scales roughly as F ≈ kp * dx: "
            "lowering stiffness along constrained or tight-clearance axes yields to contact, while keeping higher "
            "stiffness along lifting/pulling axes prevents droop or stall."
        ),
    )
    kp_ori: Vec3JsonList | None = Field(
        default=None,
        description=(
            "Optional per-call OSC orientation stiffness [krx, kry, krz] in N*m/rad (each in [0, 600]); "
            "reverts to the active controller's kp_ori after this call. Lowering kp_ori lets the wrist align "
            "naturally with hinged handles or constrained contacts."
        ),
    )
    include_images: bool = Field(
        default=True,
        description="Whether to render and attach RGB camera image(s) to the returned observation (default true).",
    )
    camera_names: CameraNamesList | None = Field(
        default=None,
        description="Optional camera filter for returned RGB images; default returns all cameras.",
    )

    @field_validator("stop_conditions", mode="before")
    @classmethod
    def _coerce_stop_conditions(cls, value: Any) -> Any:
        if isinstance(value, StopConditionsNoFT) and not isinstance(value, StopConditions):
            return StopConditions(**value.model_dump())
        return value

    @model_validator(mode="after")
    def _check_goal_present(self) -> "ExecuteInput":
        if isinstance(self.gripper, (int, float)) and not (0.0 <= float(self.gripper) <= 0.15):
            raise ValueError(f"numeric gripper width must be in [0.0, 0.15] m, got {self.gripper}")
        if self.kp_pos is not None and any(v < 0 or v > 1500 for v in self.kp_pos):
            raise ValueError("kp_pos entries must be in [0, 1500]")
        if self.kp_ori is not None and any(v < 0 or v > 600 for v in self.kp_ori):
            raise ValueError("kp_ori entries must be in [0, 600]")
        dual_has_motion = self.dual_arm is not None and any(
            getattr(self.dual_arm, f) is not None for f in _DUAL_MOTION_FIELDS
        )
        dual_has_gripper = self.dual_arm is not None and (
            self.dual_arm.gripper_left is not None or self.dual_arm.gripper_right is not None
        )
        if self.q_waypoints_path is not None and (
            dual_has_motion or any(x is not None for x in (self.ee_poses, self.q_target, self.q_waypoints, self.custom_goal))
        ):
            raise ValueError(
                "q_waypoints_path cannot be combined with ee_poses, q_target, q_waypoints, "
                "custom_goal, or dual_arm motion fields"
            )
        if (
            self.ee_poses is None
            and self.q_target is None
            and self.q_waypoints is None
            and self.q_waypoints_path is None
            and not dual_has_motion
            and self.custom_goal is None
            and self.gripper is None
            and not dual_has_gripper
            and self.duration_s is None
        ):
            raise ValueError(
                "execute requires at least one of 'ee_poses', 'q_target', 'q_waypoints', 'q_waypoints_path', "
                "'dual_arm' motion/gripper, 'custom_goal', 'gripper', or explicit 'duration_s'"
            )
        active_motion = [
            name
            for name, present in (
                ("ee_poses", self.ee_poses is not None),
                ("q_target", self.q_target is not None),
                ("q_waypoints", self.q_waypoints is not None),
                ("dual_arm", dual_has_motion),
            )
            if present
        ]
        if len(active_motion) > 1:
            raise ValueError(
                f"conflicting motion target modes {active_motion}; specify at most one of "
                "'ee_poses', 'q_target', 'q_waypoints', or 'dual_arm' motion fields"
            )
        if (
            self.dual_arm is not None
            and not dual_has_motion
            and not dual_has_gripper
            and self.ee_poses is None
            and self.q_target is None
            and self.q_waypoints is None
            and self.q_waypoints_path is None
            and self.gripper is None
        ):
            raise ValueError(
                "dual_arm selector requires 'ee_poses', 'q_target', 'q_waypoints', 'q_waypoints_path', 'gripper', or a 'dual_arm' motion/gripper field"
            )
        if self.q_waypoints is not None:
            expected_len = len(self.q_waypoints[0])
            if not (1 <= expected_len <= 32):
                raise ValueError(f"q_waypoints[0] must have length in [1, 32], got {expected_len}")
            for idx, wp in enumerate(self.q_waypoints):
                if len(wp) != expected_len:
                    raise ValueError(f"q_waypoints[{idx}] must have length {expected_len}, got {len(wp)}")
        if self.duration_s is None:
            if self.ee_poses is not None and any(wp.duration_s is not None for wp in self.ee_poses):
                explicit_durs = [wp.duration_s for wp in self.ee_poses if wp.duration_s is not None]
                total = math.fsum(explicit_durs) * len(self.ee_poses) / len(explicit_durs)
                if total < MIN_SEGMENT_DURATION_S - 1e-9 or total > MAX_SEGMENT_DURATION_S + 1e-9:
                    raise ValueError(
                        f"inferred duration_s ({total:.3f}s) from ee_poses[].duration_s must be in "
                        f"[{MIN_SEGMENT_DURATION_S:g}, {MAX_SEGMENT_DURATION_S:g}] s"
                    )
                self.duration_s = min(MAX_SEGMENT_DURATION_S, max(MIN_SEGMENT_DURATION_S, float(total)))
            else:
                self.duration_s = 1.5
        return self


class ExecuteResult(_StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION)
    episode_id: str
    steps_executed: int = Field(ge=0)
    sim_time_start_s: float
    sim_time_end_s: float
    elapsed_wall_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Wall-clock seconds elapsed since episode backend initialization.",
    )
    tool_wall_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Wall-clock seconds spent inside this execute call (simulation/rendering only; excludes model inference latency).",
    )
    remaining_wall_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Wall-clock seconds remaining before episode timeout_s (if configured).",
    )
    stop_trigger: str = Field(
        description="Measured stop trigger: 'duration_elapsed', 'tolerance_reached', 'policy_stop', 'max_force_threshold', 'min_force_threshold', 'guard_obstacle_contact', 'guard_arm_table_contact', 'guard_force_limit', 'guard_controller_error', 'episode_time_limit'."
    )
    waypoints_completed: int = Field(ge=0)
    tolerance_checked: list[str] | None = Field(
        default=None,
        description=(
            "Target tolerance dimensions checked on the final motion segment (e.g. ['pos_tol_m'], "
            "['pos_tol_m','ori_tol_rad'], ['q_tol_rad']); empty [] when a motion target ran without "
            "target tolerances in stop_conditions (so waypoints_completed counts scheduled segments executed, "
            "not verified arrival)."
        ),
    )
    ee_pos_residual_m: list[float] | None = Field(
        default=None, description="Signed final target minus measured EE position [dx,dy,dz] (m)."
    )
    ee_pos_residual_norm_m: float | None = None
    ee_ori_residual_rad: float | None = None
    q_residual_norm_rad: float | None = None
    force_mean_n: float
    force_peak_n: float
    peak_force_ee_pos_m: list[float] | None = Field(
        default=None,
        description="World-frame EE position [x, y, z] (m) at the tick where force_peak_n occurred.",
    )
    peak_force_world_n: list[float] | None = Field(
        default=None,
        description=(
            "World-frame 3D contact reaction force [fx, fy, fz] (N) at the peak-force step of this segment "
            "(matching observe().state['wrench_world_n_nm'][:3] sign, norm == force_peak_n; emitted only on "
            "environments with a live F/T sensor, omitted otherwise)."
        ),
    )
    final_force_world_n: list[float] | None = Field(
        default=None,
        description=(
            "World-frame 3D contact reaction force [fx, fy, fz] (N) on the final step of this segment "
            "(matching observe().state['wrench_world_n_nm'][:3] sign; emitted only on environments with a "
            "live F/T sensor, omitted otherwise)."
        ),
    )
    max_torque_saturation_ratio: float
    guard_events: list[str] = Field(
        default_factory=list,
        description="Measured runner safety-guard events during this segment (world state is NOT rolled back).",
    )
    ik_status: dict[str, dict[str, Any]] | None = Field(
        default=None,
        description="Per-arm IK solve status from the final kinematic step (e.g. {'left': {'ok': True, 'err': 0.001}}).",
    )
    arm_residuals: dict[str, dict[str, Any]] | None = Field(
        default=None,
        description="Per-arm final pose and joint residuals for dual_arm goals.",
    )
    episode_safety: dict[str, int] | None = Field(
        default=None,
        description=(
            "Legacy optional alias for cumulative robot-sensor safety counters; omitted on wire output "
            "(read observation.state['episode_safety'] instead)."
        ),
    )
    trace_path: str = Field(
        description="Workspace path to .npz time-series trace for this segment (t, q, dq, ee_pos, wrench, torques, saturation)."
    )
    policy_info: dict[str, Any] | None = Field(
        default=None,
        description="Optional bounded (<= 2 KiB JSON) diagnostic dict returned via action['info'] by a custom controller.",
    )
    error: str | None = None
    observation: ObservationV1


# --- Tool 4: submit --------------------------------------------------------


class SubmitInputV1(_StrictModel):
    episode_id: EpisodeId
    reason: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional concise completion or termination summary recorded in episode metadata.",
    )
    feedback: FeedbackList | None = Field(
        default=None,
        description="Optional concrete tool-UX feedback notes recorded with the episode artifact.",
    )


class SubmitResultV1(_StrictModel):
    schema_version: str = Field(default=SCHEMA_VERSION)
    episode_id: str
    status: SubmitStatusV1
    reason: str | None = None
    sim_time_s: float
    steps_total: int


def schema_hash() -> str:
    """Deterministic SHA-256 hash over all v1 input/output JSON schemas."""
    models = [
        PixelPointQuery,
        UnprojectedPoint,
        ObserveInputV1,
        ObservationV1,
        SetControllerInput,
        ControllerResult,
        DualArmGoal,
        ExecuteInput,
        ExecuteResult,
        SubmitInputV1,
        SubmitResultV1,
    ]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "models": {cls.__name__: cls.model_json_schema() for cls in models},
    }
    # Preserve the historical v1 fingerprint used by existing rollout manifests.
    payload["models"]["ExecuteInput"]["properties"].pop("q_waypoints_path")
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
