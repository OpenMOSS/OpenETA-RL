"""PC2 real-robot backend bridging NUC client, cameras, sandbox, and Clean MCP."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from eta_runtime.control_v1.control_math import (
    parse_manifest_camera,
    rpy_xyz_to_quat_wxyz,
    select_patch_depth_m,
    unproject_pixels,
)
from eta_runtime.control_v1.sandbox import CustomControllerError, SandboxedTorquePolicy
from eta_runtime.mcp.result import CameraFrame

from .client import NucClientError, NucControlClient
from .contracts import build_real_robot_spec, build_real_robot_system_prompt, build_real_tool_schemas


CameraProvider = Callable[[Sequence[str] | None], dict[str, dict[str, Any]]]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _encode_png(rgb: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class RealRobotBackend:
    """Real-robot episode backend exposing the exact 4-tool ``clean`` async surface."""

    def __init__(
        self,
        *,
        episode_id: str,
        task_prompt: str,
        workspace_dir: Path | str,
        nuc_client: NucControlClient,
        camera_provider: CameraProvider | None = None,
        curobo_planner: Any = None,
        timeout_s: float = 1800.0,
        python_bin: str = "python3",
        pixel_origin: str = "center",
        camera_frame_target: str = "base",
        sandbox_uid: int | None = None,
    ) -> None:
        self.episode_id = str(episode_id)
        self.task_prompt = str(task_prompt)
        self.workspace_dir = Path(workspace_dir).resolve()
        self.nuc = nuc_client
        self._camera_provider = camera_provider
        self.curobo_planner = curobo_planner
        self.timeout_s = float(timeout_s)
        self.python_bin = str(python_bin)
        self._pixel_origin = str(pixel_origin)
        self._camera_frame_target = str(camera_frame_target)
        self._sandbox_uid = sandbox_uid

        self.obs_dir = self.workspace_dir / "obs"
        self.traces_dir = self.workspace_dir / "traces"
        self.robot_dir = self.workspace_dir / "robot"
        for d in (self.obs_dir, self.traces_dir, self.robot_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.capabilities = self.nuc.get_capabilities()
        self._active_controller: dict[str, Any] = dict(self.capabilities.get("active_controller") or {"mode": self.capabilities.get("default_mode", "joint_traj")})
        self._custom_policy: SandboxedTorquePolicy | None = None
        self._custom_rate_hz: float = 30.0
        self._step_count = 0
        self._segment_count = 0
        self._capture_count = 0
        self._last_capture_id: str | None = None
        self._state_emitted = False
        self._closing = False
        self._submitted = False
        self._active_segment_id: int | None = None
        self._cancel_evt = asyncio.Event()
        self._lock = asyncio.Lock()

        # Probe initial cameras for robot_spec.json static camera metadata
        init_cams_meta: dict[str, dict[str, Any]] = {}
        if self._camera_provider is not None:
            try:
                raw_cams = self._camera_provider(None)
                for cname, cdata in raw_cams.items():
                    rgb = np.asarray(cdata["rgb"], dtype=np.uint8)
                    init_cams_meta[cname] = {
                        "wh": [int(rgb.shape[1]), int(rgb.shape[0])],
                        "pixel_origin": cdata.get("pixel_origin", self._pixel_origin),
                        "camera_frame_target": cdata.get("camera_frame_target", self._camera_frame_target),
                        "near_m": cdata.get("near_m", 0.15),
                        "far_m": cdata.get("far_m", 3.0),
                        "mounted_on": cdata.get("mounted_on", "world"),
                        "intrinsic": np.asarray(cdata["intrinsic"], dtype=np.float64).tolist(),
                        "camera_to_world": np.asarray(cdata["camera_to_world"], dtype=np.float64).tolist()
                        if cdata.get("camera_to_world") is not None
                        else None,
                    }
            except Exception:
                init_cams_meta = {}

        self.robot_spec = build_real_robot_spec(self.capabilities, cameras=init_cams_meta)
        _atomic_write_json(self.robot_dir / "robot_spec.json", self.robot_spec)
        # Compatibility shim so `from robot.vision_utils import ...` works seamlessly
        (self.robot_dir / "__init__.py").write_text("", encoding="utf-8")
        (self.robot_dir / "vision_utils.py").write_text(
            '"""Compatibility shim delegating to unified robot_sdk.vision."""\n'
            "from robot_sdk.vision import *  # noqa: F401,F403\n",
            encoding="utf-8",
        )
        _atomic_write_json(
            self.obs_dir / "episode_metadata.json",
            {
                "episode_id": self.episode_id,
                "task": self.task_prompt,
                "environment_kind": "real_hardware",
                "camera_names": sorted(init_cams_meta.keys()),
                "trace_dir": "traces",
                "robot_spec_path": "robot/robot_spec.json",
                "timeout_s": self.timeout_s,
            },
        )
        self._publish_state(self.nuc.state())

    def system_prompt(self) -> str:
        return build_real_robot_system_prompt(
            self.robot_spec,
            python_bin=self.python_bin,
            timeout_s=self.timeout_s,
            has_curobo=self.curobo_planner is not None,
        )

    def tool_schemas(self) -> dict[str, dict[str, Any]]:
        return build_real_tool_schemas(self.capabilities, has_curobo=self.curobo_planner is not None)

    def _publish_state(self, state: dict[str, Any]) -> None:
        snap = {
            "step": self._step_count,
            "segment": self._segment_count,
            "last_capture_id": self._last_capture_id,
            "state": state,
            "active_controller": dict(self._active_controller),
            "episode_safety": {
                "machine_state": state.get("machine_state"),
                "fault": state.get("fault"),
                "hardware_safety_envelope": self.robot_spec.get("hardware_safety_envelope"),
            },
        }
        _atomic_write_json(self.obs_dir / "state.json", snap)

    def _save_capture(
        self,
        camera_names: Sequence[str] | None,
        *,
        include_frames: bool,
    ) -> tuple[str, dict[str, Any], list[CameraFrame]]:
        if self._camera_provider is None:
            raise RuntimeError("no camera_provider configured on RealRobotBackend")
        st_before = self.nuc.state()
        raw_cams = self._camera_provider(camera_names)
        t_cap_ns = time.monotonic_ns()
        self._capture_count += 1
        cid = f"call_{self._capture_count:03d}"
        cap_dir = self.obs_dir / cid
        cap_dir.mkdir(parents=True, exist_ok=True)

        base_map = (
            {"left": self.capabilities["arms"]["left"]["base_to_world"], "right": self.capabilities["arms"]["right"]["base_to_world"]}
            if self.capabilities.get("dual_arm") and isinstance(self.capabilities.get("arms"), dict)
            else {"arm": self.capabilities.get("base_to_world", np.eye(4).tolist())}
        )
        manifest_cams: dict[str, Any] = {}
        views_out: dict[str, Any] = {}
        frames: list[CameraFrame] = []

        for cname, cdata in raw_cams.items():
            rgb = np.asarray(cdata["rgb"], dtype=np.uint8)
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
            png_bytes = _encode_png(rgb)
            (cap_dir / f"{cname}_rgb.png").write_bytes(png_bytes)
            depth_rel: str | None = None
            if cdata.get("depth") is not None:
                depth_arr = np.asarray(cdata["depth"], dtype=np.float32)
                np.save(cap_dir / f"{cname}_depth.npy", depth_arr, allow_pickle=False)
                depth_rel = f"obs/{cid}/{cname}_depth.npy"
            c_entry: dict[str, Any] = {
                "wh": [w, h],
                "intrinsic": np.asarray(cdata["intrinsic"], dtype=np.float64).tolist(),
                "pixel_origin": cdata.get("pixel_origin", self._pixel_origin),
                "camera_frame_target": cdata.get("camera_frame_target", self._camera_frame_target),
                "near_m": float(cdata.get("near_m", 0.15)),
                "far_m": float(cdata.get("far_m", 3.0)),
                "mounted_on": str(cdata.get("mounted_on", "world")),
                "rgb_path": f"obs/{cid}/{cname}_rgb.png",
                "depth_path": depth_rel,
            }
            if cdata.get("camera_to_world") is not None:
                c_entry["camera_to_world"] = np.asarray(cdata["camera_to_world"], dtype=np.float64).tolist()
            elif cdata.get("camera_to_base") is not None:
                c_entry["camera_to_base"] = np.asarray(cdata["camera_to_base"], dtype=np.float64).tolist()
            for opt_key in ("t_capture_ns", "ee_shift_during_capture_m", "wrist_pose_stale"):
                if opt_key in cdata and cdata[opt_key] is not None:
                    c_entry[opt_key] = cdata[opt_key]
            manifest_cams[cname] = c_entry
            views_out[cname] = {"wh": [w, h], "rgb": c_entry["rgb_path"], "depth": depth_rel}
            if include_frames:
                frames.append(CameraFrame(name=cname, mime_type="image/png", data=png_bytes, width=w, height=h))

        manifest = {
            "capture_id": cid,
            "step": self._step_count,
            "capture_wall_ns": t_cap_ns,
            "robot_state_nuc_ns": st_before.get("t_nuc_ns"),
            "convention": {
                "axes": "opencv",
                "depth": "metric_axial_z_m",
                "invalid_depth": "nan",
                "pixel_origin": self._pixel_origin,
                "camera_frame_target": self._camera_frame_target,
            },
            "base_to_world": base_map,
            "cameras": manifest_cams,
        }
        _atomic_write_json(cap_dir / "cameras.json", manifest)
        self._last_capture_id = cid
        self._publish_state(st_before)
        return cid, views_out, frames

    def _query_saved_capture(
        self, capture_id: str, point_queries: dict[str, list[list[float]]]
    ) -> dict[str, list[list[float] | None]]:
        if Path(capture_id).name != capture_id:
            raise ValueError(f"invalid capture_id {capture_id!r}")
        cap_dir = self.obs_dir / capture_id
        manifest_path = cap_dir / "cameras.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"capture {capture_id!r} not found")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        results: dict[str, list[list[float] | None]] = {}
        for cname, coords in point_queries.items():
            cam_meta = (manifest.get("cameras") or {}).get(cname)
            if isinstance(cam_meta, dict) and cam_meta.get("wrist_pose_stale"):
                raise ValueError(
                    f"camera {cname!r} moved >5 mm during capture; re-observe while stationary before 3D point_queries"
                )
            parsed = parse_manifest_camera(manifest, cname, strict=True)
            depth_path = cap_dir / f"{cname}_depth.npy"
            if not depth_path.is_file():
                results[cname] = [None for _ in coords]
                continue
            depth = np.load(depth_path, allow_pickle=False)
            h, w = parsed["height"], parsed["width"]
            out_pts: list[list[float] | None] = []
            for xy in coords:
                x01, y01 = float(xy[0]), float(xy[1])
                if not (0.0 <= x01 <= 1.0 and 0.0 <= y01 <= 1.0):
                    raise ValueError(
                        f"point_queries expects normalized [x01, y01] in [0, 1], got [{x01}, {y01}]; "
                        "use robot_sdk Frame.at(u, v) for native pixel coordinates"
                    )
                u_px = int(round(x01 * (w - 1)))
                v_px = int(round(y01 * (h - 1)))
                if not (0 <= u_px < w and 0 <= v_px < h):
                    out_pts.append(None)
                    continue
                d_c = float(depth[v_px, u_px])
                near_m, far_m = parsed["near_m"], parsed["far_m"]
                if not (np.isfinite(d_c) and d_c >= near_m and (far_m is None or d_c <= far_m)):
                    out_pts.append(None)
                    continue
                patch = depth[max(0, v_px - 1) : min(h, v_px + 2), max(0, u_px - 1) : min(w, u_px + 2)]
                mask = np.isfinite(patch) & (patch >= near_m)
                if far_m is not None:
                    mask &= patch <= far_m
                z_m = select_patch_depth_m(patch[mask], d_c, min_depth_m=near_m, max_depth_m=far_m)
                xyz = unproject_pixels([u_px, v_px], z_m, parsed["intrinsic"], parsed["camera_to_world"], pixel_offset=parsed["pixel_offset"])
                out_pts.append([round(float(v), 5) for v in xyz])
            results[cname] = out_pts
        return results

    async def observe(
        self,
        *,
        delivery: str = "images",
        camera_names: Sequence[str] | None = None,
        capture_id: str | None = None,
        point_queries: dict[str, list[list[float]]] | None = None,
        include_state: bool | None = None,
    ) -> tuple[dict[str, Any], list[CameraFrame]]:
        async with self._lock:
            if point_queries is not None:
                cid = capture_id or self._last_capture_id
                if not cid:
                    raise ValueError("capture_id is required when querying points before any capture")
                pts = self._query_saved_capture(cid, point_queries)
                payload: dict[str, Any] = {"capture_id": cid, "point_queries": pts}
                if include_state:
                    st = self.nuc.state()
                    self._publish_state(st)
                    payload["state"] = st
                    self._state_emitted = True
                return payload, []

            if delivery == "state":
                st = self.nuc.state()
                self._publish_state(st)
                self._state_emitted = True
                return {"step": self._step_count, "state": st, "active_controller": dict(self._active_controller)}, []

            if delivery not in ("images", "files"):
                raise ValueError(f"unknown delivery {delivery!r}; expected 'images', 'files', or 'state'")
            cid, views, frames = self._save_capture(camera_names, include_frames=(delivery == "images"))
            payload = {"step": self._step_count, "capture_id": cid, "views": views}
            want_state = (not self._state_emitted) if include_state is None else bool(include_state)
            if want_state:
                st = self.nuc.state()
                payload["state"] = st
                self._state_emitted = True
            return payload, frames

    def _read_workspace_code(self, code_path: str) -> str:
        rel = Path(code_path)
        if rel.is_absolute():
            raise ValueError("code_path must be relative to workspace")
        resolved = (self.workspace_dir / rel).resolve()
        if not str(resolved).startswith(str(self.workspace_dir) + os.sep):
            raise ValueError("code_path escapes workspace")
        if not resolved.is_file():
            raise FileNotFoundError(f"code_path {code_path!r} not found")
        text = resolved.read_text(encoding="utf-8")
        if len(text) > 32768:
            raise ValueError("custom policy code exceeds 32768 chars")
        return text

    async def set_controller(self, params: dict[str, Any]) -> tuple[dict[str, Any], list[CameraFrame]]:
        async with self._lock:
            if self._submitted or self._closing:
                raise RuntimeError("episode already submitted")
            req = dict(params)
            mode = str(req.get("mode", ""))
            code = req.pop("code", None)
            code_path = req.pop("code_path", None)

            new_policy: SandboxedTorquePolicy | None = None
            if mode == "custom":
                if (code is None) == (code_path is None):
                    raise ValueError("custom mode requires exactly one of 'code' or 'code_path'")
                src = str(code) if code is not None else self._read_workspace_code(str(code_path))
                rate_hz = float(req.get("rate_hz") or 30.0)
                st0 = self.nuc.state()
                pol = SandboxedTorquePolicy(
                    src,
                    robot_spec=str(self.robot_dir / "robot_spec.json"),
                    step_timeout_s=max(0.05, 0.8 / max(5.0, rate_hz)),
                    uid=self._sandbox_uid,
                    action_space="bounded_reference",
                    dof=int(self.capabilities["arm_dof"]),
                    dual_arm=bool(self.capabilities.get("dual_arm", False)),
                    side_dof=int(self.capabilities["arm_dof"]) // 2 if self.capabilities.get("dual_arm") else None,
                    workspace_dir=self.workspace_dir,
                )
                try:
                    # Zero-motion dry-run validation on live state before installing
                    pol.evaluate_action(st0, {})
                except Exception:
                    pol.close()
                    raise
                new_policy = pol
                self._custom_rate_hz = rate_hz

            try:
                nuc_rep = self.nuc.configure(req)
            except Exception:
                if new_policy is not None:
                    new_policy.close()
                raise
            if self._custom_policy is not None:
                self._custom_policy.close()
            self._custom_policy = new_policy
            self._active_controller = dict(nuc_rep.get("active_controller") or {})
            self._publish_state(self.nuc.state())
            return nuc_rep, []

    def _load_q_waypoints_file(self, path_str: str) -> list[list[float]]:
        rel = Path(path_str)
        if rel.is_absolute():
            raise ValueError("q_waypoints_path must be relative to workspace")
        resolved = (self.workspace_dir / rel).resolve()
        if not str(resolved).startswith(str(self.workspace_dir) + os.sep):
            raise ValueError("q_waypoints_path escapes workspace")
        if resolved.suffix == ".npy":
            arr = np.load(resolved, allow_pickle=False)
        elif resolved.suffix == ".npz":
            with np.load(resolved, allow_pickle=False) as z:
                key = "q" if "q" in z.files else z.files[0]
                arr = z[key]
        else:
            raise ValueError(f"unsupported q_waypoints_path suffix {resolved.suffix!r} (expected .npy or .npz)")
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != int(self.capabilities["arm_dof"]):
            raise ValueError(f"q_waypoints shape {arr.shape} does not match arm_dof={self.capabilities['arm_dof']}")
        if arr.shape[0] > 64:
            idx = np.linspace(0, arr.shape[0] - 1, 64).round().astype(int)
            arr = arr[idx]
        return arr.tolist()

    def _normalize_gripper_arg(self, g: Any) -> float | None:
        if g is None:
            return None
        w_range = ((self.capabilities.get("gripper_geometry") or {}).get("width_range_m")) or [0.0, 0.085]
        if isinstance(g, str):
            low = g.strip().lower()
            if low == "open":
                return float(w_range[1])
            if low == "close":
                return float(w_range[0])
            raise ValueError(f"gripper string must be 'open' or 'close', got {g!r}")
        return float(g)

    def _write_segment_trace(self, segment: int, result: dict[str, Any]) -> None:
        samples = result.get("samples") or []
        summary = {k: v for k, v in result.items() if k != "samples"}
        arrays: dict[str, Any] = {
            "summary_json": np.asarray(json.dumps(summary, ensure_ascii=False)),
        }
        if samples:
            arrays["t_nuc_ns"] = np.asarray([int(s.get("t_nuc_ns", 0)) for s in samples], dtype=np.int64)
            if samples[0].get("q") is not None:
                arrays["q"] = np.asarray([s["q"] for s in samples], dtype=np.float64)
            if samples[0].get("dq") is not None:
                arrays["dq"] = np.asarray([s["dq"] for s in samples], dtype=np.float64)
            if samples[0].get("ee_pos_m") is not None:
                arrays["ee_pos"] = np.asarray([s["ee_pos_m"] for s in samples], dtype=np.float64)
            if samples[0].get("ee_quat_wxyz") is not None:
                arrays["ee_quat"] = np.asarray([s["ee_quat_wxyz"] for s in samples], dtype=np.float64)
            if samples[0].get("force_norm_n") is not None:
                arrays["force"] = np.asarray(
                    [np.nan if s.get("force_norm_n") is None else float(s["force_norm_n"]) for s in samples],
                    dtype=np.float64,
                )
        out_path = self.traces_dir / f"trace_{segment:04d}.npz"
        np.savez(out_path, **arrays)

    async def execute(self, params: dict[str, Any]) -> tuple[dict[str, Any], list[CameraFrame]]:
        async with self._lock:
            if self._submitted or self._closing:
                raise RuntimeError("episode already submitted")
            req = dict(params)
            include_images = bool(req.pop("include_images", False))
            camera_names = req.pop("camera_names", None)

            # Build normalized goal
            goal: dict[str, Any] = {}
            if req.get("ee_poses") is not None:
                norm_poses = []
                for p in req["ee_poses"]:
                    item = {"pos": list(p["pos"])}
                    if p.get("quat_wxyz") is not None and p.get("euler_xyz") is not None:
                        raise ValueError("specify only one of quat_wxyz or euler_xyz")
                    if p.get("quat_wxyz") is not None:
                        item["quat_wxyz"] = list(p["quat_wxyz"])
                    elif p.get("euler_xyz") is not None:
                        item["quat_wxyz"] = rpy_xyz_to_quat_wxyz(p["euler_xyz"]).tolist()
                    if p.get("duration_s") is not None:
                        item["duration_s"] = float(p["duration_s"])
                    norm_poses.append(item)
                goal["ee_poses"] = norm_poses
            if req.get("q_target") is not None:
                goal["q_target"] = list(req["q_target"])
            if req.get("q_waypoints") is not None:
                goal["q_waypoints"] = [list(q) for q in req["q_waypoints"]]
            if req.get("q_waypoints_path") is not None:
                goal["q_waypoints"] = self._load_q_waypoints_file(str(req["q_waypoints_path"]))
            if req.get("dual_arm") is not None:
                da = dict(req["dual_arm"])
                for g_key in ("gripper_left", "gripper_right"):
                    if da.get(g_key) is not None:
                        da[g_key] = self._normalize_gripper_arg(da[g_key])
                goal["dual_arm"] = da
            if req.get("gripper") is not None:
                goal["gripper"] = self._normalize_gripper_arg(req["gripper"])
            if req.get("custom_goal") is not None:
                goal["custom_goal"] = dict(req["custom_goal"])

            overrides = {
                k: req[k]
                for k in ("kp_pos", "kp_ori", "damping", "kp_joint", "kd_joint", "use_local_frame", "wrench_ff")
                if req.get(k) is not None
            }

            self._segment_count += 1
            seg_id = self._segment_count
            self._cancel_evt.clear()
            self._active_segment_id = seg_id
            st_fresh = self.nuc.state()
            start_body = {
                "sample_id": st_fresh.get("sample_id"),
                "goal": goal,
                "overrides": overrides,
                "duration_s": req.get("duration_s"),
                "stop_conditions": req.get("stop_conditions") or {},
            }
            seg_started = False
            try:
                start_rep = self.nuc.start(seg_id, start_body)
                if "immediate_result" in start_rep:
                    seg_res = start_rep["immediate_result"]
                else:
                    seg_started = True
                    seg_res = await self._drive_active_segment(
                        seg_id,
                        duration_s=float(start_rep.get("duration_s", 10.0)),
                        custom_goal=goal.get("custom_goal") or {},
                    )
                    seg_started = False
            except BaseException:
                if seg_started:
                    try:
                        self.nuc.stop(seg_id, reason="execute_cancelled")
                    except Exception:
                        pass
                raise
            finally:
                self._active_segment_id = None

            self._step_count += 1
            self._write_segment_trace(seg_id, seg_res)
            final_state = seg_res.get("state") or self.nuc.state()
            self._publish_state(final_state)

            payload: dict[str, Any] = {
                "step": self._step_count,
                "segment": seg_id,
                "steps_executed": int(seg_res.get("steps_executed", 0)),
                "stop_trigger": seg_res.get("stop_trigger"),
                "state": final_state,
                "force_peak_n": seg_res.get("force_peak_n") if self.capabilities.get("has_ft_sensor") else None,
            }
            if seg_res.get("guard_events"):
                payload["guard_events"] = list(seg_res["guard_events"])
            if seg_res.get("clamped_fields"):
                payload["clamped_fields"] = list(seg_res["clamped_fields"])
            if seg_res.get("error"):
                payload["error"] = seg_res["error"]

            frames: list[CameraFrame] = []
            if include_images:
                try:
                    cid, views, frames = self._save_capture(camera_names, include_frames=True)
                    payload["capture_id"] = cid
                    payload["views"] = views
                except Exception as exc:
                    payload["capture_error"] = str(exc)
            return payload, frames

    async def _drive_active_segment(
        self,
        seg_id: int,
        *,
        duration_s: float,
        custom_goal: dict[str, Any],
    ) -> dict[str, Any]:
        is_custom = self._active_controller.get("mode") == "custom" and self._custom_policy is not None
        period_s = (1.0 / max(5.0, self._custom_rate_hz)) if is_custom else 0.05
        t_start = time.monotonic()
        deadline = t_start + duration_s + 2.0
        step_idx = 0

        while time.monotonic() < deadline:
            if self._cancel_evt.is_set():
                return self.nuc.stop(seg_id, reason="preempted_by_submit")
            target_t = t_start + step_idx * period_s
            wait_s = max(0.001, min(period_s, target_t - time.monotonic())) if step_idx > 0 else 0.001
            res = self.nuc.pop_segment_result(seg_id, timeout_s=wait_s)
            if res is not None:
                return res
            step_idx += 1
            latest = self.nuc.latest_state or self.nuc.state()
            sample_id = latest.get("sample_id")
            if is_custom:
                assert self._custom_policy is not None
                try:
                    act = self._custom_policy.evaluate_action(latest, custom_goal)
                except CustomControllerError as exc:
                    stop_res = self.nuc.stop(seg_id, reason=f"custom_error:{exc}")
                    stop_res.setdefault("error", str(exc))
                    return stop_res
                wire_act: dict[str, Any] = {"stop": bool(act.stop)}
                if act.reason is not None:
                    wire_act["reason"] = act.reason
                if act.pos is not None:
                    wire_act["pos"] = act.pos.tolist()
                if act.quat_wxyz is not None:
                    wire_act["quat_wxyz"] = act.quat_wxyz.tolist()
                if act.q_target is not None:
                    wire_act["q_target"] = act.q_target.tolist()
                if act.q_left is not None:
                    wire_act["q_left"] = act.q_left.tolist()
                if act.q_right is not None:
                    wire_act["q_right"] = act.q_right.tolist()
                if act.left_pos is not None:
                    wire_act["left_pos"] = act.left_pos.tolist()
                if act.left_quat_wxyz is not None:
                    wire_act["left_quat_wxyz"] = act.left_quat_wxyz.tolist()
                if act.right_pos is not None:
                    wire_act["right_pos"] = act.right_pos.tolist()
                if act.right_quat_wxyz is not None:
                    wire_act["right_quat_wxyz"] = act.right_quat_wxyz.tolist()
                if act.gains is not None:
                    wire_act["gains"] = act.gains
                if act.wrench_ff is not None:
                    wire_act["wrench_ff"] = act.wrench_ff.tolist()
                if act.force_target_n is not None:
                    wire_act["force_target_n"] = float(act.force_target_n)
                if act.gripper is not None:
                    wire_act["gripper"] = self._normalize_gripper_arg(act.gripper)
                if act.gripper_left is not None:
                    wire_act["gripper_left"] = self._normalize_gripper_arg(act.gripper_left)
                if act.gripper_right is not None:
                    wire_act["gripper_right"] = self._normalize_gripper_arg(act.gripper_right)
                try:
                    upd = self.nuc.update(seg_id, wire_act, sample_id=sample_id)
                except NucClientError:
                    res2 = self.nuc.pop_segment_result(seg_id, timeout_s=0.5)
                    if res2 is not None:
                        return res2
                    raise
                if upd.get("stopped") and isinstance(upd.get("result"), dict):
                    return upd["result"]
            else:
                try:
                    self.nuc.renew(seg_id, sample_id=sample_id)
                except NucClientError:
                    res2 = self.nuc.pop_segment_result(seg_id, timeout_s=0.5)
                    if res2 is not None:
                        return res2
                    raise
            # Yield cleanly to asyncio loop without overshooting monotonic period
            rem = (t_start + step_idx * period_s) - time.monotonic()
            if rem > 0.002:
                await asyncio.sleep(min(rem, 0.01))
            else:
                await asyncio.sleep(0)

        return self.nuc.stop(seg_id, reason="pc2_wait_timeout")

    async def submit(self, *, reason: str | None = None, feedback: Sequence[str] | None = None) -> tuple[dict[str, Any], list[CameraFrame]]:
        # Atomically reject queued/subsequent execute/set_controller calls & preempt in-flight motion immediately!
        self._closing = True
        self._cancel_evt.set()
        active_seg = self._active_segment_id
        if active_seg is not None:
            stop_rep = self.nuc.stop(active_seg, reason="episode_submit")
            if stop_rep.get("error"):
                raise RuntimeError(f"failed to confirm stop before submit: {stop_rep['error']}")

        async with self._lock:
            if self._submitted:
                return {"status": "already_submitted", "segment": self._segment_count}, []
            stop_rep = self.nuc.stop(self._segment_count, reason="episode_submit")
            if stop_rep.get("error"):
                raise RuntimeError(f"failed to confirm stop before submit: {stop_rep['error']}")
            if self._custom_policy is not None:
                self._custom_policy.close()
                self._custom_policy = None
            self._submitted = True
            return {
                "status": "submitted",
                "segment": self._segment_count,
                "reason": reason,
                "feedback": list(feedback) if feedback is not None else None,
            }, []

    def close(self) -> None:
        if self._custom_policy is not None:
            self._custom_policy.close()
            self._custom_policy = None


__all__ = ["CameraProvider", "RealRobotBackend"]
