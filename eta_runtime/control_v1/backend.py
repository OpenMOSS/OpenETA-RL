"""Persistent episode façade for the closed-loop control MCP v1 profile."""

from __future__ import annotations

import asyncio
import hashlib
import inspect as inspect
import json
import math as math
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace as _dc_replace
from io import BytesIO as BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image as Image, ImageDraw as ImageDraw

from eta_runtime.mcp.result import CameraFrame

from . import SCHEMA_VERSION as SCHEMA_VERSION
from ._backend_motion import _BackendMotion, _MotionPlan, _MotionResult, _load_waypoints
from ._backend_observations import _BackendObservations
from ._curobo_model import MAX_CUROBO_WAYPOINTS_LEAN
from .controllers import ActiveController, ControllerParams, build_public_control_spec
from .controllers import orientation_error_world as orientation_error_world, quat_wxyz_to_rot as quat_wxyz_to_rot
from .sandbox import CustomControllerError as CustomControllerError
from .schemas import (
    MAX_Q_WAYPOINTS,
    CameraFiles as CameraFiles,
    ControllerResult,
    DualArmGoal as DualArmGoal,
    ExecuteInput,
    ExecuteResult,
    ObservationV1,
    ObserveInputLegacyPilot,
    ObserveInput,
    PixelPointQuery,
    PoseTarget,
    SetControllerInput,
    StopConditions as StopConditions,
    SubmitResultV1,
    SubmitStatusV1,
    UnprojectedPoint as UnprojectedPoint,
    schema_hash as schema_hash,
)
from .libero_env import LiberoPandaEnv, resolve_libero_variant
from .robocasa_env import RoboCasaPandaEnv, resolve_robocasa_variant
from .robosuite_env import (
    GRIPPER_MAX_WIDTH_M as GRIPPER_MAX_WIDTH_M,
    GRIPPER_MIN_WIDTH_M as GRIPPER_MIN_WIDTH_M,
    RobosuitePandaEnv,
    resolve_robosuite_task_name,
)
from .robotwin_env import RoboTwinEnv, resolve_robotwin_spec
from .verifier import VerifierVerdict, verify_episode
from .vlabench_env import VLABenchEnv, resolve_vlabench_variant
from .wipe_env import CONTROL_DT, ObstacleWipeEnv, WIPE_MARKER_RULE as WIPE_MARKER_RULE

ABLATION_PROFILES = ("full", "pose_only", "baseline_move_to", "controller_only")


@dataclass(frozen=True)
class ObservationOutcomeV1:
    observation: ObservationV1
    frames: list[CameraFrame]


@dataclass(frozen=True)
class CompactObservationOutcome:
    observation: dict[str, Any]
    frames: list[CameraFrame]


@dataclass(frozen=True)
class ExecuteOutcomeV1:
    result: ExecuteResult
    frames: list[CameraFrame]


@dataclass(frozen=True)
class CleanExecuteOutcome(ExecuteOutcomeV1):
    report_force_peak: bool


def _create_env(variant: str, seed: int, render_offscreen: bool) -> Any:
    common = {"variant": variant, "seed": seed, "render_offscreen": render_offscreen}
    if (libero := resolve_libero_variant(variant)) is not None:
        backend_kind, suite_name, task_id = libero
        return LiberoPandaEnv(backend_kind=backend_kind, suite_name=suite_name, task_id=task_id, **common)
    if (task := resolve_robocasa_variant(variant)) is not None:
        return RoboCasaPandaEnv(task_name=task, **common)
    if (vla := resolve_vlabench_variant(variant)) is not None:
        suite, task = vla
        return VLABenchEnv(task_name=task, suite=suite, **common)
    if (rt := resolve_robotwin_spec(variant)) is not None:
        task, randomization = rt
        return RoboTwinEnv(task_name=task, randomization=randomization, **common)
    if (task := resolve_robosuite_task_name(variant)) is not None:
        return RobosuitePandaEnv(task_name=task, **common)
    return ObstacleWipeEnv(**common)


class ControlV1Backend(_BackendMotion, _BackendObservations):
    """Single-episode persistent backend behind the 4-tool MCP v1 server."""

    def __init__(
        self,
        *,
        episode_id: str,
        variant: str = "clear",
        seed: int = 0,
        workspace_dir: Path | str,
        artifact_dir: Path | str,
        profile: str = "full",
        render_offscreen: bool = True,
        expose_depth_files: bool = False,
        tool_contract: Literal["v1", "legacy_pilot", "clean"] = "clean",
        episode_uid: int | None = None,
        uid: int | None = None,
        curobo_mode: bool = False,
        curobo_interface: Literal["mcp", "lib"] = "mcp",
        timeout_s: float | None = None,
        expose_success_criteria: bool | None = None,
        raw_benchmark_prompt: bool = False,
    ) -> None:
        if profile not in ABLATION_PROFILES:
            raise ValueError(f"Unknown profile {profile!r}; expected one of {ABLATION_PROFILES}")
        if curobo_interface not in ("mcp", "lib"):
            raise ValueError(f"Unknown curobo_interface {curobo_interface!r}; expected 'mcp' or 'lib'")
        from .success_criteria import build_success_criteria, should_expose_success_criteria

        self.episode_id = episode_id
        self.variant = variant
        self.seed = int(seed)
        self.profile = profile
        self.expose_depth_files = bool(expose_depth_files)
        self._raw_benchmark_prompt = bool(raw_benchmark_prompt)
        self._expose_success_criteria = (
            False
            if self._raw_benchmark_prompt
            else should_expose_success_criteria(
                expose_success_criteria, variant=variant, seed=int(seed), default_dropout_rate=0.0
            )
        )
        self.tool_contract = tool_contract
        self.episode_uid = episode_uid if episode_uid is not None else uid
        self.uid = uid
        self.curobo_mode = bool(curobo_mode)
        self.curobo_interface: Literal["mcp", "lib"] = curobo_interface
        self.timeout_s = float(timeout_s) if timeout_s is not None and float(timeout_s) > 0.0 else None
        # Single time limit: when a wall-clock timeout is active, do not impose a redundant sim-time guillotine.
        self._enforce_sim_time_limit = self.timeout_s is None
        self._wall_start_monotonic = time.monotonic()
        self._lock: asyncio.Lock | None = None
        self._sync_lock = threading.RLock()
        self._event_log_lock = threading.Lock()
        self._inflight_task: asyncio.Task[Any] | None = None
        self._closed = False
        self._checker_error: str | None = None

        self.workspace_dir = Path(workspace_dir).resolve()
        self.artifact_dir = Path(artifact_dir).resolve()
        self.obs_dir = self.workspace_dir / ".eta-obs" / episode_id
        if tool_contract == "clean":
            self._assert_no_symlink_under(self.workspace_dir, self.obs_dir)
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.env = _create_env(variant, seed, render_offscreen)
        self.curobo_planner: Any = None
        self.controller: ActiveController | None = None
        # Structural slab geometry stays in memory.
        self._static_support_cuboids_world: list[dict[str, Any]] = list(
            getattr(self.env, "_static_support_cuboids_world", None) or ()
        )
        try:
            self._robot_files = self.env.export_robot_workspace(self.workspace_dir)
            from .curobo_bridge import (
                create_curobo_backend,
                export_curobo_workspace,
                patch_robot_spec_curobo_fields,
            )

            curobo_meta = export_curobo_workspace(self.env, self.workspace_dir, curobo_mode=self.curobo_mode)
            self._robot_files.update(curobo_meta.get("exported_files", {}))
            self._robot_workspace_rel = {
                k: str(Path(v).resolve().relative_to(self.workspace_dir))
                for k, v in self._robot_files.items()
                if v is not None
            }
            if self.curobo_mode and self.curobo_interface == "mcp":
                has_dual_curobo = (
                    self._robot_files.get("curobo_left_yml_path") is not None
                    and self._robot_files.get("curobo_right_yml_path") is not None
                )
                if has_dual_curobo:
                    self.curobo_planner = create_curobo_backend(
                        left_yml_path=self._robot_files.get("curobo_left_yml_path")
                        or self._robot_files["curobo_yml_path"],
                        left_tool_frame=curobo_meta.get("curobo_left_tool_frame") or "fl_tcp",
                        right_yml_path=self._robot_files.get("curobo_right_yml_path"),
                        right_tool_frame=curobo_meta.get("curobo_right_tool_frame") or "fr_tcp",
                        default_arm=str(
                            curobo_meta.get("curobo_default_arm")
                            or getattr(self.env, "_active_arm", "right")
                        ),
                    )
                else:
                    self.curobo_planner = create_curobo_backend(
                        self._robot_files["curobo_yml_path"],
                        tool_frame=curobo_meta["curobo_tool_frame"],
                        right_yml_path=self._robot_files.get("curobo_right_yml_path"),
                    )
            self._robot_spec: dict[str, Any] = {}
            spec_file = self._robot_files.get("spec_path")
            if spec_file and Path(spec_file).is_file():
                try:
                    self._robot_spec = json.loads(Path(spec_file).read_text(encoding="utf-8"))
                except Exception:
                    self._robot_spec = {}
            self._arm_dof = int(len(self.env.q_home))
            raw_dt = getattr(self.env, "control_dt", None)
            if raw_dt is None:
                raw_dt = getattr(self.env, "_control_dt_s", None)
            if raw_dt is None:
                hz = getattr(self.env, "control_hz", None)
                if hz is not None and float(hz) > 0:
                    raw_dt = 1.0 / float(hz)
            if raw_dt is None and hasattr(self.env, "scene") and hasattr(self.env.scene, "public_spec"):
                raw_dt = self.env.scene.public_spec().get("control_dt_s")
            self._control_dt = float(raw_dt) if raw_dt is not None else CONTROL_DT
            self._supports_direct_torque = (
                bool(getattr(self.env, "supports_direct_torque", True))
                and self._robot_files.get("mjcf_path") is not None
                and self._arm_dof == 7
            )
            if hasattr(self.env, "has_ft_sensor"):
                self._has_ft_sensor = bool(getattr(self.env, "has_ft_sensor"))
            elif "has_ft_sensor" in self._robot_spec:
                self._has_ft_sensor = bool(self._robot_spec["has_ft_sensor"])
            else:
                self._has_ft_sensor = bool(self._supports_direct_torque)
            self._supports_force_stops = self._has_ft_sensor or bool(
                self._robot_spec.get("contact_force_signal") or getattr(self.env, "contact_force_signal", None)
            )
            # Single-pass SSOT robot_spec.json merge (NEVER writes static_support_cuboids_world).
            if spec_file and Path(spec_file).is_file():
                self._robot_spec = patch_robot_spec_curobo_fields(self._robot_spec, curobo_meta)
                self._robot_spec.setdefault("has_ft_sensor", self._has_ft_sensor)
                if not self._enforce_sim_time_limit and self._robot_spec.get("max_episode_time_s") is not None:
                    self._robot_spec["max_episode_time_s"] = None
                control_spec = build_public_control_spec(
                    supports_direct_torque=self._supports_direct_torque,
                    has_ft_sensor=self._has_ft_sensor,
                    control_dt_s=self._control_dt,
                    force_guard_n=getattr(getattr(self.env, "scene", None), "force_guard_n", None),
                    dual_arm=bool(getattr(self.env, "dual_arm", False)),
                    variant_family=self._robot_spec.get("variant_family"),
                    variant=self.variant,
                    q_home=self.env.q_home,
                    control_substeps=getattr(self.env, "_control_substeps", None),
                )
                for k, v in control_spec.items():
                    self._robot_spec.setdefault(k, v)
                try:
                    export = self._v3_robot_spec_export() if self.tool_contract == "clean" else self._robot_spec
                    Path(spec_file).write_text(json.dumps(export, indent=2) + "\n", encoding="utf-8")
                except Exception:
                    pass
            self._full_scene_dict: dict[str, Any] = dict(self.env.scene.full_dict())
            self._public_scene_dict: dict[str, Any] = (
                dict(self.env.scene.public_spec())
                if hasattr(self.env.scene, "public_spec")
                else {"variant": self.variant, "seed": self.seed}
            )
            self._success_criteria: dict[str, Any] | None = None
            stale_checker = self.workspace_dir / "robot" / "task_checker.py"

            def _unlink_stale_checker() -> None:
                if stale_checker.exists() or stale_checker.is_symlink():
                    self._assert_no_symlink_under(self.workspace_dir, stale_checker)
                    stale_checker.unlink(missing_ok=True)
                pycache = self.workspace_dir / "robot" / "__pycache__"
                if pycache.is_dir() and not pycache.is_symlink():
                    for pyc in pycache.glob("task_checker*.pyc"):
                        self._assert_no_symlink_under(self.workspace_dir, pyc)
                        pyc.unlink(missing_ok=True)

            if self._expose_success_criteria:
                robot_dir = self.workspace_dir / "robot"
                self._assert_no_symlink_under(self.workspace_dir, robot_dir)
                robot_dir.mkdir(parents=True, exist_ok=True)
                checker_src = str(getattr(self.env, "_task_checker_source", "") or "").strip()
                checker_rel: str | None = "robot/task_checker.py" if checker_src else None
                self._success_criteria = build_success_criteria(
                    self.env,
                    full_scene_dict=self._full_scene_dict,
                    public_scene_dict=self._public_scene_dict,
                    has_ft_sensor=self._has_ft_sensor,
                    task_description=(
                        str(self.env.task_description()) if hasattr(self.env, "task_description") else None
                    ),
                    task_checker_rel_path=checker_rel,
                )
                if checker_src:
                    eta_ov = str((self._success_criteria.get("task_predicate") or {}).get("eta_override") or "").strip()
                    if eta_ov and eta_ov not in checker_src:
                        checker_src = f"{checker_src}\n\n# ETA effective runtime override (also enforced at submit):\n# {eta_ov}"
                    checker_path = robot_dir / "task_checker.py"
                    self._assert_no_symlink_under(self.workspace_dir, checker_path)
                    if checker_path.exists():
                        checker_path.chmod(0o644)
                    checker_path.write_text(checker_src + "\n", encoding="utf-8")
                    checker_path.chmod(0o444)
                    checker_rel = str(checker_path.resolve().relative_to(self.workspace_dir))
                    self._robot_files["task_checker_path"] = str(checker_path)
                    self._robot_workspace_rel["task_checker_path"] = checker_rel
                else:
                    _unlink_stale_checker()
                crit_path = robot_dir / "success_criteria.json"
                self._assert_no_symlink_under(self.workspace_dir, crit_path)
                if crit_path.exists():
                    crit_path.chmod(0o644)
                crit_path.write_text(
                    json.dumps(self._success_criteria, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                crit_path.chmod(0o444)
                self._robot_files["success_criteria_path"] = str(crit_path)
                self._robot_workspace_rel["success_criteria_path"] = str(
                    crit_path.resolve().relative_to(self.workspace_dir)
                )
            else:
                stale_crit = self.workspace_dir / "robot" / "success_criteria.json"
                if stale_crit.exists() or stale_crit.is_symlink():
                    self._assert_no_symlink_under(self.workspace_dir, stale_crit)
                    stale_crit.unlink(missing_ok=True)
                _unlink_stale_checker()
            if self.tool_contract not in ("legacy_pilot", "clean"):
                stale_pilot_meta = self.workspace_dir / "obs" / "episode_metadata.json"
                if stale_pilot_meta.exists() or stale_pilot_meta.is_symlink():
                    self._assert_no_symlink_under(self.workspace_dir, stale_pilot_meta)
                    stale_pilot_meta.unlink(missing_ok=True)

            # Torque-capable adapters start in stiff OSC with home null-space.
            if self._supports_direct_torque:
                default_params = ControllerParams(q_null=tuple(float(v) for v in self.env.q_home))
                self.controller = ActiveController(
                    default_params,
                    q_default=self.env.q_home,
                    robot_mjcf=self._robot_files["mjcf_path"],
                    uid=self.uid,
                )

            self.submitted = False
            self._submitted_verdict: VerifierVerdict | None = None
            self._initial_observe_sent = False
            if self.tool_contract != "clean":
                self._pilot_controller_dirty = True
            self._call_index = 0
            self._obs_index = 0
            self._segment_index = 0
            self._events_path = self.artifact_dir / "mcp_events.jsonl"
            self._trace_path = self.artifact_dir / "trace.npz"
            self._meta_path = self.artifact_dir / "episode_meta.json"
            self._verdict_path = self.artifact_dir / "verdict.json"

            self._init_episode_trace()
            self._obs_retreat_grace_used: bool = False
            self._tbl_retreat_grace_used: bool = False
            self._max_force_grace_used: bool = False
            self._nonft_guard_state: dict[str, tuple[int, float, float]] = {}
            self._nonft_retract_state: dict[str, tuple[tuple[float, ...] | None, tuple[float, ...] | None, int]] = {}

            self._write_meta(include_full=False)
            if self.tool_contract in ("legacy_pilot", "clean"):
                self._init_pilot_observations()
            if self.tool_contract == "clean":
                self._write_v3_state()
        except BaseException:
            if self.controller is not None:
                try:
                    self.controller.close()
                except Exception:
                    pass
            if self.curobo_planner is not None:
                try:
                    self.curobo_planner.destroy()
                except Exception:
                    pass
            try:
                self.env.close()
            except Exception:
                pass
            raise

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or getattr(self, "_lock_loop", None) is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def _call_under_sync_lock(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        with self._sync_lock:
            if self._closed:
                raise RuntimeError(f"ControlV1Backend {self.episode_id!r} is closed")
            return fn(*args, **kwargs)

    async def _run_locked(
        self,
        fn: Callable[..., Any],
        /,
        *args: Any,
        _cancel_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> Any:
        async with self._get_lock():
            loop = asyncio.get_running_loop()
            prev = self._inflight_task
            if prev is not None and not prev.done() and prev.get_loop() is loop:
                try:
                    await asyncio.shield(prev)
                except asyncio.CancelledError:
                    raise
                except BaseException:
                    pass
                finally:
                    if prev.done() and self._inflight_task is prev:
                        self._inflight_task = None
            task = asyncio.ensure_future(
                asyncio.to_thread(self._call_under_sync_lock, fn, *args, **kwargs)
            )

            def _consume_exc(t: asyncio.Task[Any]) -> None:
                if not t.cancelled():
                    _ = t.exception()

            task.add_done_callback(_consume_exc)
            self._inflight_task = task
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                if _cancel_event is not None:
                    _cancel_event.set()
                raise
            finally:
                if task.done() and self._inflight_task is task:
                    self._inflight_task = None

    @property
    def can_set_controller(self) -> bool:
        return self.profile in ("full", "controller_only") and (
            self._supports_direct_torque or self._supports_joint_targets()
        )

    def _v3_robot_spec_export(self) -> dict[str, Any]:
        """Project the static disk spec without trimming the backend's calibration."""
        spec = deepcopy(self._robot_spec)
        native_modes = spec.get("control_modes") or getattr(self.env, "supported_control_modes", ())
        if self._supports_direct_torque:
            if self.can_set_controller:
                modes = native_modes or ("osc", "ik_pd", "joint_pd")
                spec["control_modes"] = list(dict.fromkeys([*modes, "custom_torque", "custom"]))
            else:
                default_mode = str((spec.get("controller_defaults") or {}).get("mode") or "osc")
                spec["control_modes"] = [default_mode]
        elif self.can_set_controller:
            spec.pop("control_modes", None)
            spec["motion_modes"] = list(native_modes)
            spec["set_controller_modes"] = ["default", "custom"]

        cameras = list(spec.get("cameras", {}).values())
        optical = cameras[0].get("optical_convention") if cameras else None
        hoist_optical = (
            isinstance(optical, str)
            and spec.get("optical_convention", optical) == optical
            and all(camera.get("optical_convention") == optical for camera in cameras)
        )
        if hoist_optical:
            spec["optical_convention"] = optical
        for camera in cameras:
            if "base_to_world" in spec and camera.get("base_to_world") == spec["base_to_world"]:
                camera.pop("base_to_world", None)
            if hoist_optical:
                del camera["optical_convention"]
            if "camera_to_grip_site" in camera or "camera_to_tcp" in camera:
                mount_transform = "camera_to_grip_site" if "camera_to_grip_site" in camera else "camera_to_tcp"
                camera["dynamic_pose_note"] = (
                    "Wrist camera moves with EE; saved observe(capture_id=..., point_queries=...) uses the camera pose "
                    f"at capture time. For live pose, compute T_world_from_ee @ {mount_transform}."
                )

        geometry = spec.get("gripper_geometry") or {}
        presets = spec.get("downward_quat_presets") or {}
        for prefix in ("default", "yaw90"):
            quat_key = f"{prefix}_downward_quat_wxyz"
            axis_key = f"{prefix}_downward_closing_world_axis"
            for axis in ("X", "Y"):
                preset = presets.get(f"jaws_world_{axis.lower()}")
                if preset is not None and geometry.get(quat_key) == preset:
                    del geometry[quat_key]
                    if geometry.get(axis_key) == f"+/-{axis} (tool +z -> world -z, fingers close along world {axis})":
                        del geometry[axis_key]
                    break

        for section, keys in (
            ("execution_dynamics", ("control_dt_s", "control_substeps")),
            ("force_sensor", ("has_ft_sensor",)),
            ("safety_guards", ("runner_force_guard_n",)),
        ):
            nested = spec.get(section, {})
            for key in keys:
                if key in nested and key in spec and nested[key] == spec[key]:
                    del nested[key]
        if not self._has_ft_sensor:
            dynamics = spec.get("execution_dynamics", {})
            dynamics.pop("probe_speed_cap_trigger", None)
            if not self._supports_force_stops:
                dynamics.pop("min_force_contact_arm_rule", None)

        # Hoist robot identity, modes, and spatial/TCP/gripper geometry to the top
        # (first screen) of robot/robot_spec.json before verbose joint/arm/camera blocks.
        lead_keys = (
            "robot",
            "variant_family",
            "task_name",
            "supports_direct_torque",
            "has_ft_sensor",
            "control_modes",
            "motion_modes",
            "set_controller_modes",
            "arm_selection",
            "active_arm_default",
            "downward_quat_presets",
            "gripper_geometry",
            "gripper_width_range_m",
            "optical_convention",
            "control_dt_s",
            "control_substeps",
            "runner_force_guard_n",
            "urdf_path",
            "mjcf_path",
            "curobo_robot_yml",
        )
        ordered = {key: spec[key] for key in lead_keys if key in spec}
        for key, value in spec.items():
            if key not in ordered:
                ordered[key] = value
        return ordered

    def _is_wipe_env(self) -> bool:
        return isinstance(self.env, ObstacleWipeEnv)

    def _wall_clock_fields(self) -> tuple[float, float | None]:
        elapsed = max(0.0, round(time.monotonic() - self._wall_start_monotonic, 2))
        remaining = max(0.0, round(self.timeout_s - elapsed, 2)) if self.timeout_s is not None else None
        return elapsed, remaining

    def _active_controller(self) -> dict[str, Any]:
        if self.controller is not None:
            if not self._supports_direct_torque:
                return {
                    "mode": self.controller.params.mode,
                    "supports_direct_torque": False,
                    "code_sha256": self.controller.params.code_sha256,
                }
            return self.controller.params.summary_dict()
        return {
            "mode": str(getattr(self.env, "default_control_mode", "kinematic_ee_pose")),
            "supports_direct_torque": False,
        }

    def _build_observation(
        self,
        *,
        include_images: bool,
        camera_names: list[str] | None = None,
        point_queries: list[PixelPointQuery] | None = None,
        coordinate_overlay: bool = True,
        display_scale: int = 2,
        include_static: bool = False,
        include_controller: bool = True,
    ) -> ObservationOutcomeV1:
        if self.tool_contract in ("legacy_pilot", "clean"):
            frames, cam_files, point_results = [], {}, []
        else:
            frames, cam_files, point_results = self._render_and_save_cameras(
                include_images=include_images,
                camera_names=camera_names,
                point_queries=point_queries,
                coordinate_overlay=coordinate_overlay,
                display_scale=display_scale,
            )
        done = self.submitted or (
            getattr(self, "_enforce_sim_time_limit", True)
            and self.env.sim_time_s >= self.env.scene.max_episode_time_s
        )
        elapsed_wall_s, remaining_wall_s = self._wall_clock_fields()
        img_w, img_h = self._native_image_size()
        effective_scale = max(1, int(display_scale)) if (coordinate_overlay or point_results) else 1
        cam_frames_summary = self._camera_frames_summary() if include_static else None
        state_out = dict(self.env.read_state())
        if self.tool_contract == "clean":
            state_out = self._lean_state(state_out)
        state_out["episode_safety"] = self._episode_safety_summary()
        gripper_geo = self._robot_spec.get("gripper_geometry") if self.tool_contract != "clean" else None
        if isinstance(gripper_geo, dict):
            from .control_math import gripper_world_bounds

            if (
                "ee_pos_m" in state_out
                and "ee_quat_wxyz" in state_out
                and "gripper_width_m" in state_out
            ):
                bounds = gripper_world_bounds(
                    state_out["ee_pos_m"],
                    state_out["ee_quat_wxyz"],
                    state_out["gripper_width_m"],
                    gripper_geo,
                    pad_offset_m=state_out.get("gripper_pad_offset_m", 0.0),
                )
                if bounds is not None:
                    state_out["gripper_world_bounds"] = bounds
            arms_state = state_out.get("arms")
            if isinstance(arms_state, dict):
                for arm_entry in arms_state.values():
                    if (
                        isinstance(arm_entry, dict)
                        and "tcp_pos_m" in arm_entry
                        and "tcp_quat_wxyz" in arm_entry
                        and "gripper_width_m" in arm_entry
                    ):
                        arm_bounds = gripper_world_bounds(
                            arm_entry["tcp_pos_m"],
                            arm_entry["tcp_quat_wxyz"],
                            arm_entry["gripper_width_m"],
                            gripper_geo,
                        )
                        if arm_bounds is not None:
                            arm_entry["gripper_world_bounds"] = arm_bounds
        obs = ObservationV1(
            episode_id=self.episode_id,
            task=self._task_description() if include_static else None,
            step=self.env.control_step,
            sim_time_s=round(self.env.sim_time_s, 4),
            elapsed_wall_s=elapsed_wall_s,
            remaining_wall_s=remaining_wall_s,
            max_episode_time_s=(
                self.env.scene.max_episode_time_s
                if (include_static and getattr(self, "_enforce_sim_time_limit", True))
                else None
            ),
            done=done,
            state=state_out,
            active_controller=self._active_controller() if include_controller else None,
            camera_names=[f.name for f in frames],
            image_native_wh=[img_w, img_h] if include_static else None,
            display_scale=effective_scale if (include_images or include_static) else None,
            rendered_width_px=(img_w * effective_scale) if (include_images or include_static) else None,
            rendered_height_px=(img_h * effective_scale) if (include_images or include_static) else None,
            camera_frames=cam_frames_summary if cam_frames_summary else None,
            camera_files=cam_files if (self.expose_depth_files and cam_files) else None,
            point_results=point_results if point_results else None,
            robot_workspace=dict(self._robot_workspace_rel) if include_static else None,
        )
        return ObservationOutcomeV1(observation=obs, frames=frames)


    async def observe(self, **kwargs: Any) -> ObservationOutcomeV1 | CompactObservationOutcome:
        if self.tool_contract == "clean":
            return await self._observe_v3(ObserveInput(**kwargs))
        if self.tool_contract == "legacy_pilot":
            return await self._observe_pilot(ObserveInputLegacyPilot(**kwargs))
        return await self._run_locked(self._observe_sync, **kwargs)

    async def _observe_pilot(self, req: ObserveInputLegacyPilot) -> CompactObservationOutcome:
        if req.episode_id is not None and req.episode_id != self.episode_id:
            raise ValueError("episode_id does not match this backend")
        return await self._run_locked(self._observe_pilot_sync, req)

    def _observe_pilot_sync(self, req: ObserveInputLegacyPilot) -> CompactObservationOutcome:
        t0_call = time.monotonic()
        self._call_index += 1
        frames: list[CameraFrame] = []
        if req.capture_id is not None:
            payload = self._query_pilot_capture(req)
        else:
            include_controller = getattr(self, "_pilot_controller_dirty", True)
            state = self._build_observation(include_images=False, include_controller=include_controller).observation
            include_fields = {"episode_id", "step", "sim_time_s", "elapsed_wall_s", "remaining_wall_s", "done", "state"}
            if include_controller:
                include_fields.add("active_controller")
            payload = state.model_dump(mode="json", include=include_fields)
            if req.delivery != "state":
                capture, frames = self._capture_pilot_images(req)
                payload.update(capture)
            self._pilot_controller_dirty = False
        payload["tool_wall_s"] = max(0.0, round(time.monotonic() - t0_call, 3))
        self._log_event({
            "call_index": self._call_index, "type": "tool_call", "tool": "observe",
            "args": req.model_dump(mode="json", exclude_unset=True),
            "step": self.env.control_step, "sim_time_s": self.env.sim_time_s,
            "capture_id": payload.get("capture_id"),
        })
        return CompactObservationOutcome(payload, frames)

    async def _observe_v3(self, req: ObserveInput) -> CompactObservationOutcome:
        return await self._run_locked(self._observe_v3_sync, req)

    def _observe_v3_sync(self, req: ObserveInput) -> CompactObservationOutcome:
        self._call_index += 1
        frames: list[CameraFrame] = []
        if req.capture_id is not None:
            payload = self._query_pilot_capture(req)
            payload["points"] = {
                name: [point.get("world_pos_m") for point in points]
                for name, points in payload["points"].items()
            }
            if req.include_state:
                payload["state"] = self._v3_wire_state(self._write_v3_state())
                self._v3_initial_state_sent = True
        else:
            payload = {"step": self.env.control_step}
            first_state_observe = not getattr(self, "_v3_initial_state_sent", False)
            want_state = (
                req.delivery == "state"
                or req.include_state
                or (first_state_observe and "include_state" not in req.model_fields_set)
            )
            if req.delivery != "state":
                capture, frames = self._capture_pilot_images(req, update_v3_state=not want_state)
                payload["capture_id"] = capture["capture_id"]
                payload["views"] = {view["camera"]: view["wh"] for view in capture["views"]}
            if want_state:
                payload["state"] = self._v3_wire_state(self._write_v3_state())
                self._v3_initial_state_sent = True
            if self.submitted or (
                self._enforce_sim_time_limit and self.env.sim_time_s >= self.env.scene.max_episode_time_s
            ):
                payload["done"] = True
        _, remaining = self._wall_clock_fields()
        if remaining is not None:
            payload["remaining_wall_s"] = round(remaining, 1)
        self._log_event({
            "call_index": self._call_index, "type": "tool_call", "tool": "observe",
            "args": req.model_dump(mode="json", exclude_unset=True),
            "step": self.env.control_step, "sim_time_s": self.env.sim_time_s,
            "capture_id": payload.get("capture_id"),
        })
        return CompactObservationOutcome(payload, frames)

    def _set_controller_sync(self, req: SetControllerInput) -> ControllerResult:
        from .controllers import CUSTOM_CONTROLLER_MODES, build_custom_policy_obs

        self._call_index += 1
        if self.submitted:
            raise ValueError("episode already submitted")
        if not self.can_set_controller:
            if not self._supports_direct_torque and not self._supports_joint_targets():
                raise ValueError("set_controller is not supported on EE-only kinematic robot backends")
            raise ValueError(f"set_controller is disabled in ablation profile {self.profile!r}")

        is_custom = req.mode in CUSTOM_CONTROLLER_MODES
        code_text: str | None = None
        code_sha: str | None = None
        extra_py: list[Path] = []
        if is_custom:
            if req.code is not None:
                code_text = req.code
            elif req.code_path is not None:
                resolved = (self.workspace_dir / req.code_path).resolve()
                try:
                    resolved.relative_to(self.workspace_dir)
                except ValueError as exc:
                    raise ValueError("code_path must stay inside the workspace directory") from exc
                if not resolved.is_file():
                    raise ValueError(f"code_path not found: {req.code_path}")
                code_text = resolved.read_text(encoding="utf-8")
                if resolved.parent != self.workspace_dir:
                    extra_py.append(resolved.parent)
            assert code_text is not None
            code_sha = hashlib.sha256(code_text.encode("utf-8")).hexdigest()
            # Persist every submitted controller source for audit/reproducibility.
            saved = self.artifact_dir / f"custom_ctrl_{self._call_index:03d}_{code_sha[:12]}.py"
            saved.write_text(code_text, encoding="utf-8")

        if not self._supports_direct_torque:
            if req.mode not in ("default", "custom"):
                raise ValueError(
                    f"mode {req.mode!r} is not supported on joint-target/non-torque backends; "
                    "use mode='custom' or mode='default'"
                )
            old_ctrl = self.controller
            if req.mode == "default":
                self.controller = None
                if old_ctrl is not None:
                    old_ctrl.close()
                if hasattr(self.env, "reset_joint_drives"):
                    self.env.reset_joint_drives()
            else:
                new_params = ControllerParams(
                    mode="custom",
                    code=code_text,
                    code_sha256=code_sha,
                    gravity_compensation=False,
                )
                dry_obs = build_custom_policy_obs(
                    self.env, supports_direct_torque=False, control_dt_s=self._control_dt
                )
                is_dual = bool(getattr(self.env, "dual_arm", False))
                new_ctrl = ActiveController(
                    new_params,
                    q_default=self.env.q_home,
                    robot_mjcf=self._robot_files.get("mjcf_path"),
                    robot_spec=self._robot_files.get("spec_path"),
                    robot_urdf=self._robot_files.get("urdf_path"),
                    validate_obs=dry_obs,
                    uid=self.uid,
                    action_space="joint_target",
                    dof=self._arm_dof,
                    dual_arm=is_dual,
                    side_dof=(self._arm_dof // 2 if is_dual else None),
                    workspace_dir=self.workspace_dir,
                    extra_pythonpath=extra_py,
                )
                self.controller = new_ctrl
                if old_ctrl is not None:
                    old_ctrl.close()
                if hasattr(self.env, "reset_joint_drives"):
                    self.env.reset_joint_drives()
        else:
            assert self.controller is not None
            if req.mode == "default":
                raise ValueError(
                    "on direct-torque backends use mode='osc', 'ik_pd', 'joint_pd', 'custom_torque', or 'custom'"
                )
            if not self._has_ft_sensor and (req.force_target_z_n is not None or req.compliance_z is True):
                raise ValueError(
                    "force_target_z_n / compliance_z is not supported because this environment has no live F/T sensor (has_ft_sensor=False)"
                )

            cur = self.controller.params
            if "force_target_z_n" in req.model_fields_set:
                eff_force_target_z_n = (
                    None
                    if (req.force_target_z_n is None or float(req.force_target_z_n) <= 0.0)
                    else float(req.force_target_z_n)
                )
            else:
                eff_force_target_z_n = cur.force_target_z_n
            new_params = ControllerParams(
                mode=req.mode,
                kp_pos=tuple(req.kp_pos) if req.kp_pos is not None else cur.kp_pos,
                kp_ori=tuple(req.kp_ori) if req.kp_ori is not None else cur.kp_ori,
                damping_ratio=req.damping_ratio if req.damping_ratio is not None else cur.damping_ratio,
                kp_joint=tuple(req.kp_joint) if req.kp_joint is not None else cur.kp_joint,
                kd_joint=tuple(req.kd_joint) if req.kd_joint is not None else cur.kd_joint,
                q_null=tuple(req.q_null) if req.q_null is not None else cur.q_null,
                k_null=req.k_null if req.k_null is not None else cur.k_null,
                kd_null=req.kd_null if req.kd_null is not None else cur.kd_null,
                null_weights=tuple(req.null_weights) if req.null_weights is not None else cur.null_weights,
                force_target_z_n=eff_force_target_z_n,
                k_force_z=req.k_force_z if req.k_force_z is not None else cur.k_force_z,
                compliance_z=req.compliance_z if req.compliance_z is not None else cur.compliance_z,
                code=code_text,
                code_sha256=code_sha,
                gravity_compensation=(
                    req.gravity_compensation
                    if req.gravity_compensation is not None
                    else cur.gravity_compensation
                ),
            )

            # Dry-run validate custom controller BEFORE replacing active controller (sim clock does NOT advance).
            dry_obs = (
                build_custom_policy_obs(
                    self.env, supports_direct_torque=True, control_dt_s=self._control_dt
                )
                if is_custom
                else None
            )
            new_ctrl = ActiveController(
                new_params,
                q_default=self.env.q_home,
                robot_mjcf=self._robot_files["mjcf_path"],
                robot_spec=self._robot_files.get("spec_path"),
                robot_urdf=self._robot_files.get("urdf_path"),
                validate_obs=dry_obs,
                uid=self.uid,
                action_space="torque",
                dof=self._arm_dof,
                workspace_dir=self.workspace_dir,
                extra_pythonpath=extra_py,
            )

            old_ctrl = self.controller
            self.controller = new_ctrl
            old_ctrl.close()

        summary = self._active_controller()
        if getattr(self, "tool_contract", "clean") != "clean":
            self._pilot_controller_dirty = True
        if getattr(self, "tool_contract", "clean") == "legacy_pilot":
            self._write_pilot_latest_controller(summary)
        elif getattr(self, "tool_contract", "clean") == "clean":
            self._write_v3_state()
        self._log_event(
            {
                "call_index": self._call_index,
                "type": "tool_call",
                "tool": "set_controller",
                "args": req.model_dump(exclude={"code"}),
                "active_controller": summary,
                "sim_time_s": round(self.env.sim_time_s, 4),
            }
        )
        return ControllerResult(
            episode_id=self.episode_id,
            installed=True,
            active_controller=summary,
            sim_time_s=round(self.env.sim_time_s, 4),
        )

    async def set_controller(self, req: SetControllerInput) -> ControllerResult:
        return await self._run_locked(self._set_controller_sync, req)

    def _execute_sync(
        self,
        req: ExecuteInput,
        *,
        cancel_event: threading.Event | None = None,
    ) -> ExecuteOutcomeV1:
        t0_call = time.monotonic()
        sim_start = self.env.sim_time_s
        if cancel_event is not None and cancel_event.is_set():
            obs_out = self._build_observation(
                include_images=False, camera_names=None, coordinate_overlay=False, display_scale=1,
                include_static=False, include_controller=False,
            )
            sim_now = round(float(sim_start), 4)
            if getattr(self, "tool_contract", "clean") == "clean":
                self._write_v3_state()
            return self._zero_step_execute(
                obs_out.observation, sim_now, sim_now, "cancelled", "execution cancelled before start",
                t0_call=t0_call,
            )
        if self.submitted:
            self._call_index += 1
            elapsed_wall_s, remaining_wall_s = self._wall_clock_fields()
            episode_safety = self._episode_safety_summary()
            state_out = {}
            if getattr(self, "tool_contract", "clean") != "clean":
                try:
                    state_out = dict(self.env.read_state())
                except Exception:
                    pass
            state_out["episode_safety"] = episode_safety
            sim_end = round(float(getattr(self.env, "sim_time_s", sim_start)), 4)
            obs_sealed = ObservationV1(
                episode_id=self.episode_id,
                step=int(getattr(self.env, "control_step", 0)),
                sim_time_s=sim_end,
                elapsed_wall_s=elapsed_wall_s,
                remaining_wall_s=remaining_wall_s,
                done=True,
                state=state_out,
                active_controller=None,
                camera_names=[],
            )
            return self._zero_step_execute(
                obs_sealed, round(sim_start, 4), sim_end, "already_submitted", "episode already submitted",
                t0_call=t0_call,
            )

        exec_req = req
        log_req = req
        file_info = None
        tick_traj = None
        is_lean = getattr(self, "tool_contract", "clean") == "clean"
        if req.q_waypoints_path is not None:
            waypoints, file_info = _load_waypoints(
                self.workspace_dir,
                req.q_waypoints_path,
                max_rows=MAX_CUROBO_WAYPOINTS_LEAN if is_lean else MAX_Q_WAYPOINTS,
            )
            tick_traj = file_info.pop("_tick_trajectory", None)
            if tick_traj is not None and tick_traj.ee_pos is not None:
                last_pos = tick_traj.ee_pos[-1].tolist()
                last_quat = tick_traj.ee_quat_wxyz[-1].tolist() if tick_traj.ee_quat_wxyz is not None else None
                exec_req = req.model_copy(
                    update={"ee_poses": [PoseTarget(pos=last_pos, quat_wxyz=last_quat)], "q_waypoints_path": None}
                )
            else:
                if len(waypoints) <= MAX_Q_WAYPOINTS:
                    log_req = req.model_copy(update={"q_waypoints": waypoints})
                exec_req = req.model_copy(update={"q_waypoints": waypoints, "q_waypoints_path": None})
        if getattr(self, "tool_contract", "clean") in ("legacy_pilot", "clean"):
            exec_req = exec_req.model_copy(update={"include_images": False, "camera_names": None})
        exec_req = self._normalize_dual_joint_req(exec_req)
        has_kp_override = exec_req.kp_pos is not None or exec_req.kp_ori is not None
        if has_kp_override:
            if not self._supports_direct_torque or self.controller is None:
                raise ValueError("per-call kp_pos/kp_ori override is only supported on direct-torque backends")
            if self.controller.params.mode != "osc":
                raise ValueError(
                    f"per-call kp_pos/kp_ori override requires active controller mode='osc' "
                    f"(current mode={self.controller.params.mode!r})"
                )
        plan = self._schedule_motion(exec_req, tick_traj=tick_traj)
        self._call_index += 1
        if not is_lean:
            self._segment_index += 1
        orig_ctrl_params = None
        if has_kp_override and self.controller is not None:
            orig_ctrl_params = self.controller.params
            self.controller.params = _dc_replace(
                orig_ctrl_params,
                kp_pos=tuple(exec_req.kp_pos) if exec_req.kp_pos is not None else orig_ctrl_params.kp_pos,
                kp_ori=tuple(exec_req.kp_ori) if exec_req.kp_ori is not None else orig_ctrl_params.kp_ori,
            )
        try:
            if self.controller is not None:
                self.controller.reset_segment_state()
            seg_buffers = self._new_segment_trace()
            motion = self._execute_waypoints(exec_req, plan, seg_buffers, cancel_event)
        finally:
            if orig_ctrl_params is not None and self.controller is not None:
                self.controller.params = orig_ctrl_params
        return self._finish_execute(log_req, sim_start, plan, seg_buffers, motion, file_info, t0_call=t0_call)

    def _zero_step_execute(
        self, obs: ObservationV1, sim_start: float, sim_end: float, trigger: str, error: str,
        *, t0_call: float | None = None,
    ) -> ExecuteOutcomeV1:
        tool_wall_s = max(0.0, round(time.monotonic() - t0_call, 3)) if t0_call is not None else None
        return ExecuteOutcomeV1(
            result=ExecuteResult(
                episode_id=self.episode_id,
                steps_executed=0,
                sim_time_start_s=sim_start,
                sim_time_end_s=sim_end,
                elapsed_wall_s=obs.elapsed_wall_s,
                tool_wall_s=tool_wall_s,
                remaining_wall_s=obs.remaining_wall_s,
                stop_trigger=trigger,
                waypoints_completed=0,
                force_mean_n=0.0,
                force_peak_n=0.0,
                max_torque_saturation_ratio=0.0,
                trace_path="",
                error=error,
                observation=obs,
            ),
            frames=[],
        )

    def _finish_execute(
        self, req: ExecuteInput, sim_start: float, plan: _MotionPlan,
        seg_buffers: dict[str, list[Any]], motion: _MotionResult,
        file_info: dict[str, Any] | None = None,
        *, t0_call: float | None = None,
    ) -> ExecuteOutcomeV1:
        lean = getattr(self, "tool_contract", "clean") == "clean"
        rel_trace = "" if lean else self._save_segment_trace(seg_buffers)
        include_images = getattr(self, "tool_contract", "clean") == "v1" and req.include_images
        obs_out = self._build_observation(
            include_images=include_images,
            camera_names=req.camera_names,
            coordinate_overlay=bool(include_images),
            display_scale=2 if include_images else 1,
            include_static=False,
            include_controller=False,
        )

        ee_res_vec, ee_res_norm, ee_ori_res, q_res_norm, arm_residuals = self._motion_residuals(
            plan, obs_out.observation.state, motion
        )
        seg_forces, seg_sat = seg_buffers["forces"], seg_buffers["sat"]
        peak_force_ee_pos_m: list[float] | None = None
        peak_force_world_n: list[float] | None = None
        final_force_world_n: list[float] | None = None
        seg_wrenches = seg_buffers.get("wrench") or []
        seg_ee = seg_buffers.get("force_ee" if getattr(self.env, "dual_arm", False) else "ee") or []
        if seg_forces:
            forces_arr = np.asarray(seg_forces, dtype=np.float64).reshape(-1)
            finite_mask = np.isfinite(forces_arr)
            if bool(np.any(finite_mask)):
                peak_idx = int(np.argmax(np.where(finite_mask, forces_arr, -np.inf)))
                if len(seg_ee) == len(seg_forces):
                    peak_ee = np.asarray(seg_ee[peak_idx], dtype=np.float64).reshape(-1)[:3]
                    if peak_ee.size == 3 and bool(np.all(np.isfinite(peak_ee))):
                        peak_force_ee_pos_m = [0.0 if round(float(x), 5) == 0.0 else round(float(x), 5) for x in peak_ee]
                if self._has_ft_sensor and len(seg_wrenches) == len(seg_forces):
                    peak_f = np.asarray(seg_wrenches[peak_idx], dtype=np.float64).reshape(-1)[:3]
                    if peak_f.size == 3 and bool(np.all(np.isfinite(peak_f))):
                        peak_force_world_n = [0.0 if round(float(x), 3) == 0.0 else round(float(x), 3) for x in peak_f]
            if self._has_ft_sensor and len(seg_wrenches) == len(seg_forces):
                final_f = np.asarray(seg_wrenches[-1], dtype=np.float64).reshape(-1)[:3]
                if final_f.size == 3 and bool(np.all(np.isfinite(final_f))):
                    final_force_world_n = [0.0 if round(float(x), 3) == 0.0 else round(float(x), 3) for x in final_f]

        tool_wall_s = max(0.0, round(time.monotonic() - t0_call, 3)) if t0_call is not None else None
        result = ExecuteResult(
            episode_id=self.episode_id,
            steps_executed=motion.steps,
            sim_time_start_s=round(sim_start, 4),
            sim_time_end_s=round(self.env.sim_time_s, 4),
            elapsed_wall_s=obs_out.observation.elapsed_wall_s,
            tool_wall_s=tool_wall_s,
            remaining_wall_s=obs_out.observation.remaining_wall_s,
            stop_trigger=motion.stop_trigger,
            waypoints_completed=motion.waypoints,
            tolerance_checked=getattr(motion, "tolerance_checked", None),
            ee_pos_residual_m=ee_res_vec,
            ee_pos_residual_norm_m=ee_res_norm,
            ee_ori_residual_rad=ee_ori_res,
            q_residual_norm_rad=q_res_norm,
            force_mean_n=round(float(np.mean(seg_forces)), 3) if seg_forces else 0.0,
            force_peak_n=round(float(np.max(seg_forces)), 3) if seg_forces else 0.0,
            peak_force_ee_pos_m=peak_force_ee_pos_m,
            peak_force_world_n=peak_force_world_n,
            final_force_world_n=final_force_world_n,
            max_torque_saturation_ratio=round(float(np.max(seg_sat)), 4) if seg_sat else 0.0,
            guard_events=motion.guard_events,
            ik_status=motion.ik,
            arm_residuals=arm_residuals,
            trace_path=rel_trace,
            policy_info=getattr(motion, "policy_info", None),
            error=motion.error,
            observation=obs_out.observation,
        )
        if lean:
            if motion.steps:
                segment = self._segment_index + 1
                result.trace_path = self._save_v3_segment_trace(seg_buffers, result, segment)
                self._segment_index = segment
            state = dict(obs_out.observation.state)
            safety = state.pop("episode_safety")
            self._write_v3_state(state=state, safety=safety)
        self._log_event(
            {
                "call_index": self._call_index,
                "type": "tool_call",
                "tool": "execute",
                "args": req.model_dump(mode="json", exclude={"q_waypoints_path"} if file_info is None else None),
                **({"waypoint_file": file_info} if file_info is not None else {}),
                "stop_trigger": motion.stop_trigger,
                "steps_executed": motion.steps,
                "guard_events": motion.guard_events,
                "ik_status": motion.ik,
                "force_mean_n": result.force_mean_n,
                "force_peak_n": result.force_peak_n,
                "ee_pos_residual_norm_m": ee_res_norm,
                "sim_time_end_s": result.sim_time_end_s,
            }
        )
        if lean:
            force_measured = self._has_ft_sensor or any(seg_buffers.get("force_measured", ()))
            return CleanExecuteOutcome(
                result=result, frames=[], report_force_peak=force_measured and max(seg_forces, default=0.0) >= 0.5,
            )
        return ExecuteOutcomeV1(result=result, frames=obs_out.frames)

    async def execute(self, req: ExecuteInput) -> ExecuteOutcomeV1:
        cancel_ev = threading.Event()
        return await self._run_locked(self._execute_sync, req, _cancel_event=cancel_ev, cancel_event=cancel_ev)

    def flush_trace(self) -> Path:
        with self._sync_lock:
            if self._submitted_verdict is None:
                self._save_episode_trace()
            return self._trace_path

    def evaluate_offline(self) -> VerifierVerdict:
        with self._sync_lock:
            if self._submitted_verdict is not None:
                return self._submitted_verdict
            self._write_meta(include_full=True)
            self.flush_trace()
            verdict = verify_episode(self._trace_path, self._meta_path, self._events_path)
            self._verdict_path.write_text(json.dumps(verdict.to_dict(), indent=2) + "\n", encoding="utf-8")
            return verdict

    def evaluate_with_submit_status(self) -> tuple[VerifierVerdict, bool]:
        with self._sync_lock:
            return self.evaluate_offline(), self.submitted

    def _submit_sync(
        self,
        *,
        reason: str | None = None,
        feedback: list[str] | None = None,
    ) -> SubmitResultV1:
        self._call_index += 1
        if feedback:
            from eta_runtime.mcp.feedback import record_tool_feedback

            record_tool_feedback(self.episode_id, feedback, root=self.artifact_dir / "feedback")
        already = self.submitted
        status = SubmitStatusV1.ALREADY_SUBMITTED if already else SubmitStatusV1.SUBMITTED
        sim_time_s = round(self.env.sim_time_s, 4)
        steps_total = self.env.control_step
        self._log_event(
            {
                "call_index": self._call_index,
                "type": "tool_call",
                "tool": "submit",
                "args": {"reason": reason, "feedback_count": len(feedback or ())},
                "status": status.value,
                "sim_time_s": sim_time_s,
            }
        )
        if not already:
            if self.controller is not None:
                self.controller.close()
            self._submitted_verdict = self.evaluate_offline()
            self.submitted = True
        return SubmitResultV1(
            episode_id=self.episode_id,
            status=status,
            reason=reason,
            sim_time_s=sim_time_s,
            steps_total=steps_total,
        )

    async def submit(
        self,
        *,
        reason: str | None = None,
        feedback: list[str] | None = None,
    ) -> SubmitResultV1:
        return await self._run_locked(self._submit_sync, reason=reason, feedback=feedback)

    def authorized_curobo_robot_ymls(self) -> dict[str, Path]:
        """Return the episode-authorized mapping from workspace-visible cuRobo YAML names to host paths."""
        mapping: dict[str, Path] = {}
        for key in ("curobo_yml_path", "curobo_left_yml_path", "curobo_right_yml_path"):
            raw = self._robot_files.get(key)
            if not raw:
                continue
            p = Path(raw).resolve()
            if not p.is_file():
                continue
            rel = self._robot_workspace_rel.get(key)
            if rel:
                mapping[rel] = p
            mapping[p.name] = p
            for abs_key in (str(p), str(Path(raw))):
                if 0 < len(abs_key) <= 256:
                    mapping[abs_key] = p
        return mapping

    def log_curobo_lib_event(self, event: dict[str, Any]) -> None:
        """Thread-safely record a per-episode cuRobo library RPC call without blocking on motion."""
        self._log_event({"type": "curobo_lib_rpc", **dict(event)}, skip_if_closed=True)

    def close(self) -> None:
        with self._sync_lock:
            with self._event_log_lock:
                if self._closed:
                    return
                self._closed = True
            try:
                if getattr(self, "curobo_planner", None) is not None:
                    try:
                        self.curobo_planner.destroy()
                    except Exception:
                        pass
                if self.controller is not None:
                    self.controller.close()
                if self._submitted_verdict is None:
                    self._write_meta(include_full=True)
                    self.flush_trace()
            finally:
                self.env.close()
