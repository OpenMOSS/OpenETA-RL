"""Observation, safety telemetry, and trace persistence for the control backend."""

from __future__ import annotations

import copy
import inspect
import json
import math
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageDraw

from eta_runtime.mcp.result import CameraFrame

from . import SCHEMA_VERSION
from ._backend_motion import _open_workspace_directory, _read_npy_header, _read_workspace_file
from .robocasa_env import RoboCasaPandaEnv
from ._subprocess_env import SubprocessMujocoControlEnv
from .robosuite_env import GRIPPER_MAX_WIDTH_M, GRIPPER_MIN_WIDTH_M
from .schemas import (
    CameraFiles, ObserveInputLegacyPilot, ObserveInput, PixelPointQuery, UnprojectedPoint,
    _sanitize_negative_zero, schema_hash,
)
from .verifier import GUARD_DAMPING_MODE, _force_violation_steps, force_veto_thresholds
from .wipe_env import WIPE_MARKER_RULE

if TYPE_CHECKING:
    from .backend import ObservationOutcomeV1
    from .schemas import ExecuteResult


# Number of recent observe() capture directories retained on disk in obs/call_NNN.
PILOT_CAPTURE_RETENTION = 64

# Segment and episode archives have distinct, stable key orders.
_SEGMENT_FIELDS = {
    "t": "sim_time_s", "q": "q", "dq": "dq", "ee": "ee_pos", "ee_quat": "ee_quat_wxyz",
    "target_ee": "target_ee_pos", "wrench": "wrench_world",
    "cmd_tau": "cmd_torque", "act_tau": "actuator_force", "sat": "torque_sat_ratio", "forces": "force_norm_n",
    "gripper_width": "gripper_width_m",
}
_V3_ARM_TRACE_FIELDS = (
    "q_cmd", "tcp_pos", "tcp_quat_wxyz", "ee_pos", "ee_quat_wxyz", "gripper_val",
    "gripper_width_m", "gripper_target_width_m", "gripper_measured_width_m",
)
_STEP_FIELDS = {
    "t": "sim_time_s", "q": "q", "dq": "dq", "ee_pos": "ee_pos", "ee_quat": "ee_quat_wxyz",
    "cmd_tau": "cmd_torque", "act_tau": "actuator_force", "wrench": "wrench_world",
    "force": "force_norm_n", "sat": "torque_sat_ratio",
}
# NPZ key -> buffer suffix, dtype, and optional width of an empty matrix (-1 is arm DoF).
_EPISODE_FIELDS = {
    "sim_time_s": ("t", np.float64, None),
    "q": ("q", np.float64, -1),
    "dq": ("dq", np.float64, -1),
    "ee_pos": ("ee_pos", np.float64, 3),
    "ee_quat_wxyz": ("ee_quat", np.float64, 4),
    "target_ee_pos": ("target_ee", np.float64, 3),
    "cmd_torque": ("cmd_tau", np.float64, -1),
    "actuator_force": ("act_tau", np.float64, -1),
    "wrench_world": ("wrench", np.float64, 6),
    "force_norm_n": ("force", np.float64, None),
    "torque_sat_ratio": ("sat", np.float64, None),
    "min_link_clearance_m": ("clearance", np.float64, None),
    "obstacle_collision": ("obs_coll", bool, None),
    "arm_table_collision": ("arm_tbl_coll", bool, None),
    "wiped_count": ("wiped", np.int32, None),
    "controller_mode": ("mode", np.str_, None),
}


def _vector(value: Any, dof: int) -> np.ndarray:
    if value is None:
        return np.zeros(dof, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return arr if arr.size == dof else np.resize(arr, dof)


class _BackendObservations:
    @staticmethod
    def _dominant_axis_str(vec: np.ndarray) -> str:
        """Format a 3D unit vector as a compact world-axis hint like '-X' or '+X-Y'."""
        v = np.asarray(vec, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n < 1e-9:
            return "?"
        v = v / n
        labels = ("X", "Y", "Z")
        order = sorted((0, 1, 2), key=lambda i: abs(float(v[i])), reverse=True)
        i0, i1 = order[0], order[1]
        s0 = f"{'+' if v[i0] >= 0 else '-'}{labels[i0]}"
        if abs(float(v[i0])) >= 0.85 or abs(float(v[i1])) < 0.35:
            return s0
        s1 = f"{'+' if v[i1] >= 0 else '-'}{labels[i1]}"
        return f"{s0}{s1}"

    def _native_image_size(self) -> tuple[int, int]:
        return (
            int(getattr(self.env, "image_width", self._robot_spec.get("image_width", 320))),
            int(getattr(self.env, "image_height", self._robot_spec.get("image_height", 240))),
        )

    def _camera_frames_summary(self) -> dict[str, dict[str, Any]]:
        """Derive compact per-camera world-frame axis summaries directly from T_c2w columns."""
        summary: dict[str, dict[str, Any]] = {}
        default_w, default_h = self._native_image_size()
        for cname in self.env.camera_names:
            cal: dict[str, Any] | None = None
            if hasattr(self.env, "camera_calibration"):
                try:
                    cal = self.env.camera_calibration(cname)
                except Exception:
                    cal = None
            if cal is None and isinstance(self._robot_spec.get("cameras"), dict):
                cal = self._robot_spec["cameras"].get(cname)
            if not isinstance(cal, dict) or "camera_to_world" not in cal:
                continue
            try:
                T_c2w = np.asarray(cal["camera_to_world"], dtype=np.float64).reshape(4, 4)
            except Exception:
                continue
            pos_w = T_c2w[:3, 3]
            right_u = T_c2w[:3, 0]
            down_v = T_c2w[:3, 1]
            fwd_d = T_c2w[:3, 2]
            mounted_on = str(cal.get("mounted_on") or "").lower()
            cname_low = str(cname).lower()
            is_moving = (
                "eye_in_hand" in cname_low
                or "wrist" in cname_low
                or "hand" in cname_low
                or cname_low in ("left_camera", "right_camera")
                or any(tok in mounted_on for tok in ("wrist", "hand", "gripper", "eef"))
                or "dynamic_pose_note" in cal
            )
            w_c = int(cal.get("width", default_w))
            h_c = int(cal.get("height", default_h))
            axis_hint = (
                f"+u≈{self._dominant_axis_str(right_u)}, "
                f"+v≈{self._dominant_axis_str(down_v)}, "
                f"view≈{self._dominant_axis_str(fwd_d)}"
            )
            summary[str(cname)] = {
                "pos_world_m": np.round(pos_w, 4).tolist(),
                "right_u_world": np.round(right_u, 4).tolist(),
                "down_v_world": np.round(down_v, 4).tolist(),
                "forward_depth_world": np.round(fwd_d, 4).tolist(),
                "native_wh": [w_c, h_c],
                "fixed_in_episode": not is_moving,
                "axis_hint": axis_hint,
            }
        return summary

    def prompt_metadata(self) -> dict[str, Any]:
        """Return live embodiment/sensor/control metadata for prompt & dataset construction."""
        spec = self._robot_spec
        pub = self._public_scene_dict
        robot_name = str(
            spec.get("robot")
            or getattr(self.env, "robot_name", None)
            or spec.get("embodiment")
            or "Franka Panda"
        )
        img_w, img_h = self._native_image_size()
        control_hz = (
            round(1.0 / self._control_dt, 3)
            if self._control_dt > 0
            else float(pub.get("control_hz", 100.0))
        )
        has_gripper = bool(getattr(self.env, "has_gripper", spec.get("has_gripper", False)))
        dual_arm = bool(getattr(self.env, "dual_arm", spec.get("dual_arm", False)))
        variant_family = str(pub.get("variant_family") or spec.get("variant_family") or "")
        is_wiper = bool(
            variant_family in ("panda_obstacle_wipe_v1", "panda_wipe_contact_v1")
            or self._is_wipe_env()
        )
        g_range = spec.get("gripper_width_range_m") or pub.get("gripper_width_range_m")
        if g_range is None and has_gripper:
            g_range = [
                float(getattr(self.env, "gripper_min_width_m", GRIPPER_MIN_WIDTH_M)),
                float(getattr(self.env, "gripper_max_width_m", GRIPPER_MAX_WIDTH_M)),
            ]
        g_mode = str(getattr(self.env, "gripper_mode", "") or "")
        if not g_mode:
            geo_mode = str((spec.get("gripper_geometry") or {}).get("mode", "")).lower()
            g_mode = "binary" if "binary" in geo_mode else "continuous"
        torque_limits = spec.get("torque_limits_nm") or pub.get("torque_limits_nm")
        supported_modes = spec.get("supported_control_modes") or getattr(
            self.env, "supported_control_modes", None
        )
        try:
            T_bw = np.asarray(self.env.base_to_world(), dtype=np.float64).reshape(4, 4)
        except Exception:
            T_bw = np.eye(4, dtype=np.float64)
        dual_arm_bases: dict[str, list[list[float]]] | None = None
        if dual_arm:
            arms_spec = spec.get("arms") if isinstance(spec.get("arms"), dict) else {}
            bases: dict[str, list[list[float]]] = {}
            for side in ("left", "right"):
                if isinstance(arms_spec.get(side), dict) and "base_to_world" in arms_spec[side]:
                    bases[side] = arms_spec[side]["base_to_world"]
                else:
                    try:
                        bases[side] = np.asarray(
                            self.env.base_to_world(side), dtype=np.float64
                        ).reshape(4, 4).tolist()
                    except Exception:
                        pass
            if bases:
                dual_arm_bases = bases
        downward_presets = spec.get("downward_quat_presets")
        tool_frame = (
            spec.get("curobo_tool_frame")
            or spec.get("ee_frame")
            or spec.get("ee_link")
            or ("wiper_tip" if is_wiper else "grip_site")
        )
        from .control_math import gripper_world_bounds

        has_gripper_world_bounds = bool(
            has_gripper
            and gripper_world_bounds(
                [0.0, 0.0, 0.5],
                [1.0, 0.0, 0.0, 0.0],
                float(g_range[1]) if g_range is not None else 0.08,
                spec.get("gripper_geometry"),
            )
            is not None
        )
        return {
            "robot_name": robot_name,
            "arm_dof": self._arm_dof,
            "image_width": img_w,
            "image_height": img_h,
            "control_hz": control_hz,
            "control_dt_s": self._control_dt,
            "can_set_controller": self.can_set_controller,
            "supports_direct_torque": self._supports_direct_torque,
            "has_ft_sensor": self._has_ft_sensor,
            "dual_arm": dual_arm,
            "dual_arm_bases": dual_arm_bases,
            "has_gripper": has_gripper,
            "has_gripper_world_bounds": has_gripper_world_bounds,
            "gripper_mode": g_mode,
            "gripper_width_range_m": list(g_range) if g_range is not None else None,
            "torque_limits_nm": list(torque_limits) if torque_limits is not None else None,
            "base_to_world": T_bw.tolist(),
            "base_pos": T_bw[:3, 3].tolist(),
            "camera_names": list(self.env.camera_names),
            "camera_frames": self._camera_frames_summary(),
            "robot_workspace_rel": dict(self._robot_workspace_rel),
            "supported_control_modes": list(supported_modes) if supported_modes is not None else None,
            "supports_ee_pose_targets": self._supports_ee_pose_targets(),
            "supports_joint_targets": self._supports_joint_targets(),
            "variant_family": variant_family or None,
            "is_wiper": is_wiper,
            "tool_frame": str(tool_frame),
            "downward_quat_presets": downward_presets,
            **{
                k: spec[k]
                for k in ("fixture_update_state_hz", "fixture_update_state_stride_control_steps")
                if k in spec
            },
            **(
                {"success_criteria": copy.deepcopy(self._success_criteria)}
                if getattr(self, "_success_criteria", None) is not None
                else {}
            ),
        }

    def _task_description(self) -> str:
        if getattr(self, "_raw_benchmark_prompt", False) and hasattr(self.env, "raw_task_description"):
            return str(self.env.raw_task_description())
        if hasattr(self.env, "task_description"):
            return str(self.env.task_description())
        f_min, f_max = self.env.scene.force_min_n, self.env.scene.force_max_n
        f_viol = self.env.scene.force_violation_n
        f_guard = self.env.scene.force_guard_n
        desc = (
            "Wipe both dirt regions (blue patch on -y and teal patch on +y) cleanly off the table using the Panda wiper pad. "
            f"{WIPE_MARKER_RULE} "
            "Keep the wiper pad roughly flat downward (within ~35 deg of vertical; strictly <= 36.9 deg) in contact with the table while maintaining "
            f"total measured contact force magnitude (3D wrench norm) within [{f_min:.1f}, {f_max:.1f}] N to wipe; "
            f"never exceed {f_guard:.1f} N on any single step and avoid sustained over-pressing above {f_viol:.1f} N "
            "(>= 5 consecutive steps or >= 8 cumulative steps fails the episode; 0 force-violation steps required), keep all arm links above "
            "the wiper pad collision-free from the table (0 arm-table collision steps allowed), and keep the entire robot "
            "(arm and wiper) collision-free from any visible tabletop or overhead obstacles (0 obstacle collision steps allowed). "
            "At home posture, the upright robot forearm sits in front of the workspace center in frontview and can partially split or occlude an overhead obstacle behind it."
        )
        if str(getattr(self.env.scene, "variant", "") or "").strip() == "case_b":
            desc += (
                " Hint: under default-posture OSC, Cartesian end-effector motions easily swing the upper arm/elbow "
                "(link3/link4) directly into the overhead obstacle even when the tabletop wiper path looks unobstructed—"
                "verify full-arm clearance or pre-position into a collision-free swiveled-elbow posture (via joint_pd / cuRobo) "
                "before running OSC, because any single obstacle contact immediately fails the episode."
            )
        return desc

    def _write_meta(self, *, include_full: bool = False) -> None:
        scene = dict(self._full_scene_dict) if include_full else dict(self._public_scene_dict)
        scene.setdefault("has_ft_sensor", bool(self._has_ft_sensor))
        meta: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "schema_hash": schema_hash(),
            "episode_id": self.episode_id,
            "profile": self.profile,
            "tool_contract": getattr(self, "tool_contract", "clean"),
            "curobo_interface": getattr(self, "curobo_interface", "mcp"),
            "success_criteria_exposed": bool(getattr(self, "_expose_success_criteria", False)),
            "raw_benchmark_prompt": bool(getattr(self, "_raw_benchmark_prompt", False)),
            "scene": scene,
            "control_dt_s": self._control_dt,
            "workspace_dir": str(self.workspace_dir),
            "artifact_dir": str(self.artifact_dir),
        }
        if include_full:
            checker_err = self._current_checker_error()
            if checker_err:
                meta["checker_error"] = checker_err
        self._meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def _log_event(self, payload: dict[str, Any], *, skip_if_closed: bool = False) -> None:
        lock = getattr(self, "_event_log_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._event_log_lock = lock
        with lock:
            if skip_if_closed and getattr(self, "_closed", False):
                return
            with self._events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, sort_keys=True) + "\n")

    @staticmethod
    def _draw_camera_overlay(
        img: Image.Image,
        *,
        camera_name: str | None = None,
        scale: int = 2,
        draw_ruler: bool = True,
        marked_points: list[tuple[int, int, int, str]] | None = None,
    ) -> Image.Image:
        """Stamp camera identity and native pixel rulers without shifting viewport bounds."""
        w, h = img.size
        scale = max(1, int(scale))
        disp_w, disp_h = w * scale, h * scale
        base = img.resize((disp_w, disp_h), Image.Resampling.BILINEAR) if scale > 1 else img
        canvas = base.convert("RGBA")
        overlay = Image.new("RGBA", (disp_w, disp_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        def banner(text: str, y: int, bottom: int, color, *, clamp: bool = True) -> None:
            right = 2 + len(text) * 6 + 6
            draw.rectangle([2, y, min(disp_w - 2, right) if clamp else right, bottom], fill=(10, 15, 28, 175))
            draw.text((5, y + 1), text, fill=color)

        if camera_name:
            banner(str(camera_name), 2, 14, (226, 232, 240, 245), clamp=False)
        if draw_ruler:
            y = 15 if camera_name else 0
            banner(f"native u:0..{w - 1} v:0..{h - 1}", y, y + 11, (254, 240, 138, 245))
        bottom = max(14, disp_h - 7)
        banner(f"[query u:0..{w - 1}, v:0..{h - 1} | {scale}x {disp_w}x{disp_h}]",
               max(2, bottom - 12), bottom, (226, 232, 240, 245))

        palette = [
            (0, 255, 255, 255),
            (255, 95, 220, 255),
            (80, 255, 110, 255),
            (255, 195, 0, 255),
            (255, 100, 100, 255),
            (130, 180, 255, 255),
        ]

        if draw_ruler:
            for dim, vertical in ((w, False), (h, True)):
                edge = disp_w if vertical else disp_h
                for tick in range(20, dim, 20):
                    p = tick * scale
                    major = tick % 40 == 0
                    length = 6 if major else 3
                    for a, b in ((0, length), (edge - length - 1, edge - 1)):
                        ends = [(a, p), (b, p)] if vertical else [(p, a), (p, b)]
                        draw.line(ends, fill=(250, 204, 21, 220), width=1)
                    if major:
                        label = str(tick)
                        box_width = len(label) * 6 + 4
                        box = (
                            (7, p - 5, 7 + box_width, p + 6) if vertical
                            else (p - box_width // 2, 7, p + box_width // 2, 18)
                        )
                        draw.rectangle(box, fill=(12, 18, 30, 155))
                        draw.text((box[0] + 2, box[1] + 1), label, fill=(254, 240, 138, 240))

        if marked_points:
            # Hollow rings + tiny non-overlapping numeric IDs (0, 1, ...) matching point_results[index]
            placed_boxes: list[tuple[int, int, int, int]] = []
            offsets = [(6, -12), (6, 4), (-18, -12), (-18, 4), (10, -22), (-22, -22), (10, 12), (-22, 12)]
            for pt_idx, u_px, v_px, _lbl in marked_points:
                col = palette[pt_idx % len(palette)]
                cx = int(round((u_px + 0.5) * scale))
                cy = int(round((v_px + 0.5) * scale))
                draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline=(0, 0, 0, 210), width=2)
                draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], outline=col, width=1)
                draw.point((cx, cy), fill=col)

                num_txt = str(pt_idx)
                bw = len(num_txt) * 6 + 4
                bh = 11

                def _label_box(dx: int, dy: int, *, cx=cx, cy=cy, bw=bw, bh=bh) -> tuple[int, int, int, int]:
                    x = min(max(1, cx + dx), disp_w - bw - 1)
                    y = min(max(1, cy + dy), disp_h - bh - 1)
                    return x, y, x + bw, y + bh

                best_box = _label_box(6, -12)
                for dx, dy in offsets:
                    cand = _label_box(dx, dy)
                    if not any(
                        not (cand[2] < ob[0] or cand[0] > ob[2] or cand[3] < ob[1] or cand[1] > ob[3])
                        for ob in placed_boxes
                    ):
                        best_box = cand
                        break
                placed_boxes.append(best_box)
                bx_mid = (best_box[0] + best_box[2]) // 2
                by_mid = (best_box[1] + best_box[3]) // 2
                if abs(bx_mid - cx) > 14 or abs(by_mid - cy) > 14:
                    draw.line([(cx, cy), (bx_mid, by_mid)], fill=col, width=1)
                draw.rectangle(best_box, fill=(10, 15, 28, 195), outline=col, width=1)
                draw.text((best_box[0] + 2, best_box[1] + 1), num_txt, fill=col)

        return Image.alpha_composite(canvas, overlay).convert("RGB")

    @staticmethod
    def _assert_no_symlink_under(allowed_root: Path, target: Path) -> None:
        """Fail closed if any path component from *allowed_root* to *target* is a symlink or escapes *allowed_root*."""
        root_res = allowed_root.resolve()
        try:
            rel = target.relative_to(allowed_root)
        except ValueError:
            try:
                rel = target.relative_to(root_res)
                allowed_root = root_res
            except ValueError as exc:
                raise RuntimeError(f"Path {target} escapes allowed root {allowed_root}") from exc
        cur = allowed_root
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                raise RuntimeError(f"Refusing privileged write through symlinked path component: {cur}")
        if not target.resolve().is_relative_to(root_res):
            raise RuntimeError(f"Resolved path {target.resolve()} escapes allowed root {root_res}")

    def _pilot_permissions(self, path: Path, mode: int) -> None:
        os.chmod(path, mode)
        if self.episode_uid is not None and os.geteuid() == 0:
            os.chown(path, self.episode_uid, self.episode_uid, follow_symlinks=False)

    def _init_pilot_observations(self) -> None:
        obs_root = self.workspace_dir / "obs"
        self._assert_no_symlink_under(self.workspace_dir, obs_root)
        obs_root.mkdir(mode=0o700, exist_ok=True)
        self._pilot_permissions(obs_root, 0o700)
        self._pilot_captures: list[str] = []
        prompt_meta = self.prompt_metadata()
        base_meta = {
            "episode_id": self.episode_id,
            "task": self._task_description(),
            "max_episode_time_s": (
                self.env.scene.max_episode_time_s if getattr(self, "_enforce_sim_time_limit", True) else None
            ),
        }
        if self.tool_contract == "clean":
            metadata = {
                **base_meta,
                "camera_names": list(prompt_meta.get("camera_names", self.env.camera_names)),
                "robot_workspace_rel": prompt_meta.get("robot_workspace_rel", {}),
                "trace_dir": self.obs_dir.relative_to(self.workspace_dir).as_posix(),
            }
        else:
            metadata = {
                **base_meta,
                **{k: v for k, v in prompt_meta.items() if k not in base_meta},
            }
        metadata_path = obs_root / "episode_metadata.json"
        with metadata_path.open("x", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2, allow_nan=False)
        self._pilot_permissions(metadata_path, 0o600)

    def _write_pilot_latest_controller(self, summary: dict[str, Any]) -> None:
        """Atomically persist active_controller into obs/latest.json (preserving any latest capture pointer)."""
        latest_doc: dict[str, Any] = {}
        if self._pilot_captures:
            last_id = self._pilot_captures[-1]
            latest_doc["capture_id"] = last_id
            latest_doc["manifest"] = str(Path("obs") / last_id / "cameras.json")
        latest_doc["active_controller"] = summary
        self._publish_v3_artifact(
            self.workspace_dir / "obs" / "latest.json",
            lambda path: path.write_text(json.dumps(latest_doc), encoding="utf-8"),
        )

    def _publish_v3_artifact(
        self, target: Path, write: Callable[[Path], Any], *, immutable: bool = False,
    ) -> None:
        parts = target.relative_to(self.workspace_dir).parts
        with _open_workspace_directory(self.workspace_dir, parts[:-1]) as parent_fd:
            root = Path(f"/proc/self/fd/{parent_fd}")
            with (
                tempfile.TemporaryDirectory(dir=root, prefix=".publish-") as private,
                _open_workspace_directory(Path(private)) as stage_fd,
            ):
                if os.fstat(stage_fd).st_uid != os.geteuid():
                    raise ValueError("observation staging directory changed ownership")
                stage = Path(f"/proc/self/fd/{stage_fd}") / target.name
                write(stage)
                if immutable:
                    stage.chmod(0o444)
                    os.link(stage, root / target.name)
                else:
                    self._pilot_permissions(stage, 0o600)
                    os.replace(stage, root / target.name)

    def _lean_state(self, state: dict[str, Any]) -> dict[str, Any]:
        omitted = {
            "step", "sim_time_s", "gripper_world_bounds", "episode_safety",
            "torque_saturation_ratio", "ee_euler_xyz_rad", "robot_uid", "embodiment",
            "supports_direct_torque", "control_mode",
        }

        def trim(raw: dict[str, Any]) -> dict[str, Any]:
            out = {key: value for key, value in raw.items() if key not in omitted}
            if any(raw.get(key) is not None for key in ("wrench_world_n_nm", "force_world_n")):
                out.pop("force_norm_n", None)
            return out

        result = trim(state)
        if not self._has_ft_sensor:
            result.pop("wrench_world_n_nm", None)
            result.pop("force_norm_n", None)
        if isinstance(self.env, SubprocessMujocoControlEnv) or (
            self._supports_direct_torque and callable(getattr(self.env, "ee_jacobian", None))
        ):
            result.pop("ee_vel_m_rad_s", None)
        if isinstance(state.get("arms"), dict):
            result["arms"] = arms = {}
            for arm, raw in state["arms"].items():
                arms[arm] = entry = trim(raw)
                if "gripper_measured_width_m" in entry:
                    measured = entry.pop("gripper_measured_width_m")
                    if measured is None and entry.get("gripper_width_m") is not None:
                        entry["gripper_width_estimated"] = True
                if entry.get("gripper_width_estimated") is False:
                    entry.pop("gripper_width_estimated")
        return _sanitize_negative_zero(result)

    @staticmethod
    def _v3_wire_state(state: dict[str, Any]) -> dict[str, Any]:
        """Strip offloaded secondary proprioception from MCP wire responses (kept in obs/state.json)."""
        wire_drop = ("dq", "gripper_target_width_m", "gripper_pad_offset_m")

        def strip_entry(raw: dict[str, Any]) -> dict[str, Any]:
            out = {key: value for key, value in raw.items() if key not in wire_drop}
            if "gripper_width_m" in out:
                out.pop("gripper_val", None)
            return out

        result = strip_entry(state)
        if isinstance(state.get("arms"), dict):
            result["arms"] = {arm: strip_entry(raw) for arm, raw in state["arms"].items()}
        return result

    @staticmethod
    def _compact_v3_controller(summary: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in summary.items():
            if value is None:
                continue
            if key == "q_null" and isinstance(value, list):
                out[key] = [round(float(v), 5) for v in value]
            else:
                out[key] = value
        return out

    def _write_v3_state(
        self, *, state: dict[str, Any] | None = None, safety: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        if state is None:
            state = self._lean_state(self.env.read_state())
        self._last_v3_state_snapshot = state
        raw_safety = self._episode_safety_summary() if safety is None else safety
        nonzero_safety = {k: v for k, v in raw_safety.items() if v}
        doc = {
            "step": self.env.control_step,
            "sim_time_s": round(float(self.env.sim_time_s), 4),
            "last_segment": self._segment_index,
            "last_capture_id": self._pilot_captures[-1] if getattr(self, "_pilot_captures", None) else None,
            "state": state,
            "active_controller": self._compact_v3_controller(self._active_controller()),
            "episode_safety": nonzero_safety,
        }
        self._publish_v3_artifact(
            self.workspace_dir / "obs" / "state.json",
            lambda path: path.write_text(json.dumps(doc, allow_nan=False), encoding="utf-8"),
        )
        return state

    def _capture_base_transforms(self, cal: dict[str, Any]) -> dict[str, Any]:
        dual = bool(getattr(self.env, "dual_arm", False))
        arms = ("left", "right") if dual else ("arm",)
        live = cal.get("base_to_world")
        if live is None:
            # The legacy RoboCasa render already publishes a live camera-to-base
            # calibration, while the proxy's base_to_world() is cached at reset.
            if isinstance(self.env, RoboCasaPandaEnv) and "camera_to_base" in cal:
                live = np.asarray(cal["camera_to_world"]) @ np.linalg.inv(cal["camera_to_base"])
            elif dual:
                live = {arm: self.env.base_to_world(arm) for arm in arms}
            else:
                live = self.env.base_to_world()
        if not isinstance(live, dict):
            live = {"arm": live}
        return {arm: np.asarray(live[arm], dtype=np.float64).reshape(4, 4).tolist() for arm in arms}

    def _capture_pilot_images(
        self, req: ObserveInputLegacyPilot | ObserveInput, *, update_v3_state: bool = True,
    ) -> tuple[dict[str, Any], list[CameraFrame]]:
        names = tuple(self.env.camera_names if req.camera_names is None else req.camera_names)
        if not names or set(names) - set(self.env.camera_names):
            raise ValueError(f"select camera_names from {list(self.env.camera_names)}")
        render = self.env.render_cameras
        try:
            if req.resolution is None:
                rendered = render(names)
            else:
                try:
                    inspect.signature(render).bind(names, resolution=req.resolution)
                except (TypeError, ValueError) as exc:
                    raise ValueError("custom camera resolution is not supported by this environment") from exc
                rendered = render(names, resolution=req.resolution)
        except (ValueError, NotImplementedError) as exc:
            if req.resolution is not None:
                raise ValueError(f"camera resolution {req.resolution} unavailable: {exc}") from exc
            raise
        except BaseException as exc:
            self._record_fatal_env_error(exc)
            raise
        if set(rendered) != set(names):
            raise ValueError(f"camera capture unavailable for {sorted(set(names) - set(rendered))}")
        calibrations = {name: self.env.camera_calibration(name) for name in rendered}
        capture_id = f"call_{self._call_index:03d}"
        relative = Path("obs") / capture_id
        pointer = {"capture_id": capture_id, "manifest": str(relative / "cameras.json")}
        cameras: dict[str, Any] = {}
        manifest = {
            "capture_id": capture_id, "step": self.env.control_step, "sim_time_s": self.env.sim_time_s,
            "convention": {
                "axes": "opencv", "depth": "metric_axial_z_m",
                "pixel_center": "u+0.5,v+0.5", "invalid_depth": "nan",
            },
            "base_to_world": self._capture_base_transforms(calibrations[names[0]]),
            "cameras": cameras,
        }
        frames: list[CameraFrame] = []
        self._assert_no_symlink_under(self.workspace_dir, self.workspace_dir / relative)
        with _open_workspace_directory(self.workspace_dir, ("obs",)) as obs_fd:
            root = Path(f"/proc/self/fd/{obs_fd}")
            with (
                tempfile.TemporaryDirectory(dir=root, prefix=".capture-") as private,
                _open_workspace_directory(Path(private)) as stage_fd,
            ):
                if os.fstat(stage_fd).st_uid != os.geteuid():
                    raise ValueError("capture staging directory changed ownership")
                stage = Path(f"/proc/self/fd/{stage_fd}") / capture_id
                stage.mkdir(mode=0o700)
                for name, (rgb, depth) in rendered.items():
                    if Path(name).name != name or name in ("", ".", ".."):
                        raise ValueError(f"invalid camera name {name!r}")
                    height, width = rgb.shape[:2]
                    if req.resolution is not None and (width, height) != req.resolution:
                        raise ValueError(f"camera {name!r} did not render requested resolution {req.resolution}")
                    if depth.shape != (height, width):
                        raise ValueError(f"camera {name!r} returned mismatched RGB and depth sizes")
                    cal = calibrations[name]
                    depth = np.array(depth, dtype=np.float32, copy=True)
                    invalid = ~np.isfinite(depth) | (depth <= 0)
                    near = cal.get("near_m")
                    if near is not None:
                        invalid |= depth < np.float32(near)
                    far = cal.get("far_m")
                    if far is not None:
                        invalid |= depth >= np.float32(far) * (1 - 1e-6)
                    depth[invalid] = np.nan
                    rgb_name, depth_name = f"{name}_rgb.png", f"{name}_depth.npy"
                    png = BytesIO()
                    Image.fromarray(rgb, mode="RGB").save(png, format="PNG")
                    png_bytes = png.getvalue()
                    (stage / rgb_name).write_bytes(png_bytes)
                    np.save(stage / depth_name, depth, allow_pickle=False)
                    cameras[name] = {
                        "wh": [width, height],
                        "intrinsic": np.asarray(cal["intrinsic"], dtype=np.float64).reshape(3, 3).tolist(),
                        "camera_to_world": np.asarray(cal["camera_to_world"], dtype=np.float64).reshape(4, 4).tolist(),
                        "rgb_path": str(relative / rgb_name), "depth_path": str(relative / depth_name),
                    }
                    if req.delivery != "files":
                        frames.append(CameraFrame(name, "image/png", png_bytes, width, height))
                (stage / "cameras.json").write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
                is_v3 = getattr(self, "tool_contract", "clean") == "clean"
                latest = None if is_v3 else stage.parent / "latest.json"
                if latest is not None:
                    latest.write_text(
                        json.dumps({**pointer, "active_controller": self._active_controller()}),
                        encoding="utf-8",
                    )
                for path in (*stage.iterdir(), *([latest] if latest is not None else [])):
                    self._pilot_permissions(path, 0o600)
                self._pilot_permissions(stage, 0o700)
                destination = root / capture_id
                if os.path.lexists(destination):
                    raise ValueError(f"capture {capture_id} already exists")
                os.rename(stage, destination)
                if latest is not None:
                    try:
                        os.replace(latest, root / "latest.json")
                    except OSError:
                        shutil.rmtree(destination)
                        raise
            self._pilot_captures.append(capture_id)
            if update_v3_state and getattr(self, "tool_contract", "clean") == "clean" and hasattr(self, "_last_v3_state_snapshot"):
                self._write_v3_state(state=self._last_v3_state_snapshot)
            while len(self._pilot_captures) > PILOT_CAPTURE_RETENTION:
                oldest = root / self._pilot_captures[0]
                try:
                    if oldest.is_dir() and not oldest.is_symlink():
                        shutil.rmtree(oldest)
                    else:
                        oldest.unlink(missing_ok=True)
                except OSError:
                    # A completed capture stays published. Retry eviction on the next capture.
                    break
                self._pilot_captures.pop(0)
        return {**pointer, "views": [{"camera": name, "wh": view["wh"]} for name, view in cameras.items()]}, frames

    def _query_pilot_capture(self, req: ObserveInputLegacyPilot | ObserveInput) -> dict[str, Any]:
        capture_id = req.capture_id
        if capture_id not in self._pilot_captures[-PILOT_CAPTURE_RETENTION:]:
            raise ValueError(f"unknown or expired capture_id {capture_id!r}")
        relative = Path("obs") / capture_id
        try:
            manifest = json.loads(_read_workspace_file(self.workspace_dir, relative / "cameras.json", 131072))
            points = self._unproject_pilot_points(req, relative, manifest)
        except FileNotFoundError as exc:
            raise ValueError(f"capture_id {capture_id!r} is no longer available") from exc
        return {"capture_id": capture_id, "capture_step": manifest["step"], "points": points}

    def _unproject_pilot_points(
        self, req: ObserveInputLegacyPilot | ObserveInput, relative: Path, manifest: dict[str, Any],
    ) -> dict[str, list[dict[str, Any]]]:
        from .control_math import _unproject_depth_uv

        results: dict[str, list[dict[str, Any]]] = {}
        for name, coords in (req.point_queries or {}).items():
            if name not in manifest["cameras"] or Path(name).name != name:
                avail = sorted(manifest["cameras"])
                raise ValueError(
                    f"camera {name!r} is missing from capture {req.capture_id} (available cameras: {avail})"
                )
            view = manifest["cameras"][name]
            width, height = view["wh"]
            try:
                raw = _read_workspace_file(self.workspace_dir, relative / f"{name}_depth.npy", 4 * 1024 * 1024)
            except FileNotFoundError:
                if isinstance(req, ObserveInput):
                    results[name] = [{} for _ in coords]
                    continue
                raise
            stream = BytesIO(raw)
            shape, order, dtype = _read_npy_header(stream)
            if shape != (height, width) or dtype != np.float32 or len(raw) - stream.tell() != height * width * 4:
                raise ValueError(f"invalid saved depth for camera {name!r}")
            depth = np.frombuffer(raw, dtype=dtype, offset=stream.tell()).reshape(shape, order="F" if order else "C")
            arr = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
            u = np.rint(arr[:, 0] * (width - 1)).astype(np.int64)
            v = np.rint(arr[:, 1] * (height - 1)).astype(np.int64)
            pixel_xy, depth_m, world_pos_m, valid = _unproject_depth_uv(
                depth,
                np.asarray(view["intrinsic"], dtype=np.float64).reshape(3, 3),
                np.asarray(view["camera_to_world"], dtype=np.float64).reshape(4, 4),
                u,
                v,
            )
            cam_results: list[dict[str, Any]] = []
            for idx in range(len(u)):
                px = [int(pixel_xy[idx, 0]), int(pixel_xy[idx, 1])]
                if bool(valid[idx]):
                    cam_results.append({
                        "pixel_xy": px,
                        "depth_m": round(float(depth_m[idx]), 4),
                        "world_pos_m": np.round(world_pos_m[idx], 4).tolist(),
                    })
                else:
                    cam_results.append({
                        "pixel_xy": px,
                        "valid": False,
                        "note": "no valid metric depth at sampled pixel",
                    })
            results[name] = cam_results
        return results

    def _render_and_save_cameras(
        self,
        *,
        include_images: bool,
        camera_names: list[str] | None = None,
        point_queries: list[PixelPointQuery] | None = None,
        coordinate_overlay: bool = True,
        display_scale: int = 2,
    ) -> tuple[list[CameraFrame], dict[str, CameraFiles], list[UnprojectedPoint]]:
        req_names = list(camera_names) if camera_names is not None else list(self.env.camera_names)
        avail_cams = tuple(getattr(self.env, "camera_names", ()) or ())
        if camera_names is not None and avail_cams:
            unknown_cams = [c for c in req_names if c not in avail_cams]
            if unknown_cams:
                raise ValueError(
                    f"unknown camera_names {unknown_cams!r}; available={list(avail_cams)}"
                )
        if not include_images and not point_queries and not self.expose_depth_files:
            return [], {}, []
        # When include_images=False and camera_names was omitted on point_queries-only calls,
        # render only the valid cameras actually queried (avoids 3-4x redundant camera renders).
        if not include_images and camera_names is None and point_queries and not self.expose_depth_files:
            render_names: list[str] = []
        else:
            render_names = list(req_names)
        for pq in point_queries or ():
            if pq.camera in avail_cams and pq.camera not in render_names:
                render_names.append(pq.camera)
        if not render_names:
            render_names = list(req_names)

        try:
            rendered = self.env.render_cameras(tuple(render_names))
        except BaseException as exc:
            self._record_fatal_env_error(exc)
            raise
        self._obs_index += 1
        tag = f"obs_{self._obs_index:04d}_step_{self.env.control_step:06d}"

        # Unproject any requested marked pixels using the freshly rendered depth maps.
        point_results: list[UnprojectedPoint] = []
        marks_by_cam: dict[str, list[tuple[int, int, int, str]]] = {}
        for idx, pq in enumerate(point_queries or ()):
            if pq.camera not in rendered:
                point_results.append(
                    UnprojectedPoint(
                        index=idx, label=pq.label, camera=pq.camera, u_px=-1, v_px=-1, valid=False,
                        note=f"unknown or unrendered camera {pq.camera!r}; available={list(self.env.camera_names)}",
                    )
                )
                continue
            rgb_arr, depth_arr = rendered[pq.camera]
            cam_h, cam_w = int(depth_arr.shape[0]), int(depth_arr.shape[1])
            up = UnprojectedPoint(
                index=idx,
                **self.env.unproject_pixel(
                    camera_name=pq.camera,
                    rgb=rgb_arr,
                    depth_m=depth_arr,
                    u=pq.u,
                    v=pq.v,
                    normalized=pq.normalized,
                    patch_radius_px=pq.patch_radius_px,
                    label=pq.label,
                ),
            )
            if up.world_pos_m is not None:
                up.world_pos_m = np.round(up.world_pos_m, 5).tolist()
            if not pq.normalized and (pq.u >= cam_w or pq.v >= cam_h):
                scale_hint = (
                    f"out of native 0..{cam_w - 1}x0..{cam_h - 1} bounds — "
                    f"divide 2x {2 * cam_w}x{2 * cam_h} display coordinates by 2"
                )
                note = f"{up.note}; {scale_hint}" if up.note else scale_hint
                up = up.model_copy(update={"note": note})
            point_results.append(up)
            if up.u_px >= 0 and up.v_px >= 0:
                short_tag = (pq.label or f"pt{idx}")[:18]
                marks_by_cam.setdefault(pq.camera, []).append((idx, up.u_px, up.v_px, short_tag))

        frames: list[CameraFrame] = []
        camera_files: dict[str, CameraFiles] = {}
        frame_root = self.workspace_dir if self.expose_depth_files else self.artifact_dir
        frame_dir = self.obs_dir if self.expose_depth_files else (self.artifact_dir / "obs_frames")
        self._assert_no_symlink_under(frame_root, frame_dir)
        frame_dir.mkdir(parents=True, exist_ok=True)
        for name, (rgb, depth_m) in rendered.items():
            rgb_file = frame_dir / f"{tag}_{name}_rgb.png"
            raw_img = Image.fromarray(rgb, mode="RGB")
            raw_img.save(rgb_file)
            cam_eff_scale = (
                max(1, int(display_scale)) if (coordinate_overlay or name in marks_by_cam) else 1
            )
            rendered_w = int(raw_img.width) * cam_eff_scale
            rendered_h = int(raw_img.height) * cam_eff_scale

            if self.expose_depth_files:
                depth_file = frame_dir / f"{tag}_{name}_depth.npy"
                np.save(depth_file, depth_m.astype(np.float32), allow_pickle=False)
                rel_rgb = str(rgb_file.relative_to(self.workspace_dir))
                rel_depth = str(depth_file.relative_to(self.workspace_dir))
                camera_files[name] = CameraFiles(
                    rgb_path=rel_rgb,
                    depth_path=rel_depth,
                    width=raw_img.width,
                    height=raw_img.height,
                    rendered_width_px=rendered_w,
                    rendered_height_px=rendered_h,
                )
            if include_images and (name in req_names or name in marks_by_cam):
                vis_img = self._draw_camera_overlay(
                    raw_img,
                    camera_name=name,
                    scale=cam_eff_scale,
                    draw_ruler=coordinate_overlay,
                    marked_points=marks_by_cam.get(name),
                )
                buf = BytesIO()
                vis_img.save(buf, format="PNG")
                frames.append(
                    CameraFrame(name=name, mime_type="image/png", data=buf.getvalue(),
                                width=vis_img.width, height=vis_img.height)
                )
        return frames, camera_files, point_results

    def _observe_sync(
        self,
        *,
        include_images: bool = True,
        camera_names: list[str] | None = None,
        point_queries: list[PixelPointQuery] | None = None,
        coordinate_overlay: bool = True,
        include_static: bool = False,
    ) -> ObservationOutcomeV1:
        t0_call = time.monotonic()
        self._call_index += 1
        emit_static = not self._initial_observe_sent or bool(include_static)
        out = self._build_observation(
            include_images=include_images,
            camera_names=camera_names,
            point_queries=point_queries,
            coordinate_overlay=coordinate_overlay,
            include_static=emit_static,
            include_controller=emit_static,
        )
        tool_wall_s = max(0.0, round(time.monotonic() - t0_call, 3))
        out = type(out)(
            observation=out.observation.model_copy(update={"tool_wall_s": tool_wall_s}),
            frames=out.frames,
        )
        self._initial_observe_sent = True
        self._log_event(
            {
                "call_index": self._call_index,
                "type": "tool_call",
                "tool": "observe",
                "args": {
                    "include_images": include_images,
                    "camera_names": camera_names,
                    "point_queries": [pq.model_dump(mode="json") for pq in (point_queries or ())],
                    "coordinate_overlay": coordinate_overlay,
                    "include_static": include_static,
                },
                "point_results_count": len(out.observation.point_results or ()),
                "sim_time_s": out.observation.sim_time_s,
                "step": out.observation.step,
            }
        )
        return out

    def _episode_safety_summary(self) -> dict[str, int]:
        """Return cumulative robot-sensor safety counters matching VerifierVerdict two-tier semantics."""
        scene_obj = getattr(self.env, "scene", None)
        f_viol_n = float(getattr(scene_obj, "force_violation_n", float("inf")))
        f_guard_n = float(getattr(scene_obj, "force_guard_n", f_viol_n + 15.0))
        task_family = str(self._full_scene_dict.get("task_family", "wipe"))
        force_viol_steps = _force_violation_steps(
            self._safety_force_transient_steps, self._safety_max_force_streak,
            self._safety_force_guard_steps, self._safety_force_peak_n,
            f_viol_n, f_guard_n, task_family.endswith("_manipulation"),
            catastrophic_streak=getattr(self, "_safety_max_catastrophic_streak", 0),
        )
        return {
            "force_violation_steps": int(force_viol_steps),
            "force_transient_steps": int(self._safety_force_transient_steps),
            "max_force_streak_steps": int(self._safety_max_force_streak),
            "force_guard_steps": int(self._safety_force_guard_steps),
            "arm_table_collision_steps": int(self._safety_arm_tbl_coll_steps),
            "obstacle_collision_steps": int(self._safety_obs_coll_steps),
        }

    def _resolve_arm_force_world_3d(
        self,
        arm_fw: Any,
        *,
        active_arm: str | None = None,
    ) -> np.ndarray:
        """Select active-arm 3D contact force vector, or sum dual-arm 3D vectors, always shaped ``(3,)``."""
        if not isinstance(arm_fw, dict) or not arm_fw:
            return np.zeros(3, dtype=np.float64)
        eff_arm = active_arm
        if eff_arm not in arm_fw:
            raw_env_arm = getattr(self.env, "active_arm", None)
            env_arm = raw_env_arm() if callable(raw_env_arm) else raw_env_arm
            eff_arm = env_arm if env_arm in arm_fw else None
        if eff_arm in arm_fw:
            val = arm_fw[eff_arm]
            if isinstance(val, (list, tuple, np.ndarray)) and len(val) >= 3:
                vec = np.asarray(val[:3], dtype=np.float64).reshape(3)
                if bool(np.all(np.isfinite(vec))):
                    return vec
        vecs = [
            np.asarray(v[:3], dtype=np.float64).reshape(3)
            for v in arm_fw.values()
            if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 3
        ]
        vecs = [v for v in vecs if bool(np.all(np.isfinite(v)))]
        return np.sum(vecs, axis=0) if vecs else np.zeros(3, dtype=np.float64)

    def _record_step_trace(
        self,
        rec: dict[str, Any],
        *,
        mode: str,
        tgt_pos: np.ndarray | None = None,
        seg_buffers: dict[str, list[Any]] | None = None,
        active_arm: str | None = None,
        effective_goal: dict[str, Any] | None = None,
    ) -> None:
        """Append one normalized step record to segment and full-episode safety/trace buffers."""
        if rec.get("checker_error") and not self._checker_error:
            self._checker_error = str(rec["checker_error"])
        target_ee_val = np.full(3, np.nan)
        if tgt_pos is not None:
            target_ee_val = tgt_pos.copy()
        elif getattr(self, "tool_contract", "clean") == "clean" and isinstance(effective_goal, dict):
            raw_pos = effective_goal.get("pos")
            if isinstance(raw_pos, (list, tuple, np.ndarray)):
                try:
                    arr = np.asarray(raw_pos, dtype=np.float64)
                except (TypeError, ValueError):
                    arr = None
                if arr is not None and arr.shape == (3,):
                    target_ee_val = arr.copy()
        if seg_buffers is not None:
            for field, source in _SEGMENT_FIELDS.items():
                if field == "target_ee":
                    seg_buffers[field].append(target_ee_val)
                else:
                    seg_buffers[field].append(rec[source])
            seg_buffers.setdefault("arm_force_world", []).append(
                self._resolve_arm_force_world_3d(rec.get("arm_force_world_n"), active_arm=active_arm)
            )
            if getattr(self, "tool_contract", "clean") == "clean":
                self._record_v3_step(seg_buffers, rec, effective_goal or {}, mode, active_arm)

        for suffix, source in _STEP_FIELDS.items():
            getattr(self, f"_buf_{suffix}").append(rec[source])
            if suffix == "ee_quat":
                self._buf_target_ee.append(target_ee_val)
        clr = rec["contacts"]["min_link_clearance_m"]
        self._buf_clearance.append(float("nan") if clr is None else float(clr))
        has_obs_coll = bool(rec["contacts"]["obstacle_contacts"])
        has_tbl_coll = bool(rec["contacts"]["arm_table_contacts"])
        self._buf_obs_coll.append(has_obs_coll)
        self._buf_arm_tbl_coll.append(has_tbl_coll)
        if seg_buffers is not None:
            seg_buffers.setdefault("obstacle_collision", []).append(has_obs_coll)
            seg_buffers.setdefault("arm_table_collision", []).append(has_tbl_coll)
        if has_obs_coll:
            self._safety_obs_coll_steps += 1
        if has_tbl_coll:
            self._safety_arm_tbl_coll_steps += 1
        if self._has_ft_sensor:
            f_val = float(rec["force_norm_n"])
            scene_obj = getattr(self.env, "scene", None)
            f_viol_n = float(getattr(scene_obj, "force_violation_n", float("inf")))
            f_guard_n = float(getattr(scene_obj, "force_guard_n", f_viol_n + 15.0))
            finite_force = math.isfinite(f_val)
            if finite_force and f_val > self._safety_force_peak_n:
                self._safety_force_peak_n = f_val
            active_force = finite_force and mode != GUARD_DAMPING_MODE
            task_family = str(getattr(self, "_full_scene_dict", {}).get("task_family", "wipe"))
            cat_thresh = float(
                force_veto_thresholds(
                    f_viol_n, f_guard_n, is_manipulation=task_family.endswith("_manipulation")
                )["catastrophic_force_n"]
            )
            if active_force and f_val > cat_thresh:
                self._safety_cur_catastrophic_streak += 1
                if self._safety_cur_catastrophic_streak > self._safety_max_catastrophic_streak:
                    self._safety_max_catastrophic_streak = self._safety_cur_catastrophic_streak
            else:
                self._safety_cur_catastrophic_streak = 0
            if active_force and f_val > f_guard_n:
                self._safety_force_guard_steps += 1
            if active_force and f_val > f_viol_n:
                self._safety_force_transient_steps += 1
                self._safety_cur_force_streak += 1
                if self._safety_cur_force_streak > self._safety_max_force_streak:
                    self._safety_max_force_streak = self._safety_cur_force_streak
            else:
                self._safety_cur_force_streak = 0
        self._buf_wiped.append(rec["wiped_count"])
        self._buf_mode.append(mode)
        self._buf_task_success.append(bool(rec.get("task_success", False)))
        self._buf_gripper_width.append(float(rec.get("gripper_width_m", float("nan"))))

    def _record_v3_step(
        self, buffers: dict[str, list[Any]], rec: dict[str, Any],
        goal: dict[str, Any], mode: str, active_arm: str | None,
    ) -> None:
        def _safe_vec(val: Any, expected_len: int | None = None) -> np.ndarray | None:
            if not isinstance(val, (list, tuple, np.ndarray)):
                return None
            try:
                arr = np.asarray(val, dtype=np.float64)
            except (TypeError, ValueError):
                return None
            if arr.ndim != 1 or (expected_len is not None and arr.shape[0] != expected_len):
                return None
            return arr.copy()

        def _safe_scalar(val: Any) -> np.ndarray | None:
            if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
                return None
            return np.asarray(float(val), dtype=np.float64)

        tick: dict[str, Any] = {
            "target_ee_quat": _safe_vec(goal.get("quat_wxyz"), 4),
            "target_q": _safe_vec(goal.get("q_target"), self._arm_dof),
            "target_gripper_width_m": _safe_scalar(goal.get("gripper_width_m")),
            "ee_vel": rec.get("ee_vel"),
            "force_world_n": rec.get("force_world_n"),
            "gripper_target_width_m": rec.get("gripper_target_width_m"),
            "gripper_pad_offset_m": rec.get("gripper_pad_offset_m"),
        }
        arm_forces = rec.get("arm_force_world_n") or {}
        arm_force_norms = rec.get("arm_force_norm_n") or {}
        arms = rec.get("arms") or {}
        if getattr(self.env, "dual_arm", False):
            arm_dof = self._arm_dof // 2
            raw_q_target = _safe_vec(goal.get("q_target"))
            for i, side in enumerate(("left", "right")):
                arm = arms.get(side, {})
                for key in _V3_ARM_TRACE_FIELDS:
                    tick[f"arm_{key}_{side}"] = arm.get(key)
                tick[f"arm_force_world_{side}"] = arm_forces.get(side, arm.get("force_world_n"))
                tick[f"arm_force_norm_n_{side}"] = arm_force_norms.get(side, arm.get("force_norm_n"))
                pose = goal.get(f"{side}_pose")
                pose = pose if isinstance(pose, dict) else {}
                tick[f"target_ee_pos_{side}"] = _safe_vec(
                    goal.get(f"{side}_pos", pose.get("pos", goal.get("pos") if active_arm == side else None)), 3,
                )
                tick[f"target_ee_quat_{side}"] = _safe_vec(
                    goal.get(f"{side}_quat_wxyz", pose.get("quat_wxyz", goal.get("quat_wxyz") if active_arm == side else None)), 4,
                )
                joints = _safe_vec(goal.get(f"{side}_q_target"), arm_dof)
                if joints is None and raw_q_target is not None:
                    if raw_q_target.shape[0] == self._arm_dof:
                        joints = raw_q_target[i * arm_dof:(i + 1) * arm_dof].copy()
                    elif active_arm == side and raw_q_target.shape[0] == arm_dof:
                        joints = raw_q_target.copy()
                tick[f"target_q_{side}"] = joints
                tick[f"target_gripper_width_m_{side}"] = _safe_scalar(goal.get(f"gripper_{side}_m"))
            if any(tick[f"target_q_{side}"] is not None for side in ("left", "right")):
                tick["target_q"] = np.concatenate([
                    tick[f"target_q_{side}"] if tick[f"target_q_{side}"] is not None else np.full(arm_dof, np.nan)
                    for side in ("left", "right")
                ])
        buffers.setdefault("v3_ticks", []).append({
            key: np.asarray(value, dtype=np.float64).copy() for key, value in tick.items() if value is not None
        })
        buffers.setdefault("controller_mode", []).append(mode)
        buffers.setdefault("wrench_measured", []).append(rec["has_wrench"])
        buffers.setdefault("force_measured", []).append(
            rec["has_wrench"] or rec["has_force_scalar"]
            or rec.get("force_world_n") is not None or bool(arm_forces or arm_force_norms)
            or any(arm.get("force_norm_n") is not None or arm.get("force_world_n") is not None for arm in arms.values())
        )

    def _normalize_step_record(
        self, rec: dict[str, Any], *, ee_arm_hint: str | None = None
    ) -> dict[str, Any]:
        """Normalize step dicts from both torque and kinematic/dual-arm adapters."""
        dof = self._arm_dof
        snap = rec.get("snap") if isinstance(rec.get("snap"), dict) else {}

        sim_time_s = rec.get("sim_time_s")
        if sim_time_s is None:
            sim_time_s = snap.get("sim_time_s", getattr(self.env, "sim_time_s", 0.0))

        q_raw = rec.get("q")
        if q_raw is None:
            q_raw = snap.get("q")
        if q_raw is None:
            q = self._current_q()
            if q.size != dof:
                q = np.resize(q, dof)
        else:
            q = _vector(q_raw, dof)

        dq_raw = rec.get("dq")
        if dq_raw is None:
            dq_raw = snap.get("dq")
        if dq_raw is None:
            dq_raw = self.env.read_state().get("dq")
        dq = _vector(dq_raw, dof)

        prefer_arm_ee = ee_arm_hint in ("left", "right") and bool(getattr(self.env, "dual_arm", False))
        if not prefer_arm_ee and rec.get("ee_pos") is not None and rec.get("ee_quat_wxyz") is not None:
            ee_pos = np.asarray(rec["ee_pos"], dtype=np.float64).reshape(3)
            ee_quat = np.asarray(rec["ee_quat_wxyz"], dtype=np.float64).reshape(4)
        else:
            arm_hint = ee_arm_hint
            if arm_hint is None and isinstance(rec.get("ik"), dict) and len(rec["ik"]) == 1:
                only_arm = next(iter(rec["ik"]))
                if only_arm in ("left", "right"):
                    arm_hint = only_arm
            arms_snap = snap.get("arms") if isinstance(snap.get("arms"), dict) else None
            arm_snap = arms_snap.get(arm_hint) if (arm_hint and isinstance(arms_snap, dict)) else None
            if (
                isinstance(arm_snap, dict)
                and arm_snap.get("tcp_pos") is not None
                and arm_snap.get("tcp_quat_wxyz") is not None
            ):
                ee_now = arm_snap["tcp_pos"]
                q_now = arm_snap["tcp_quat_wxyz"]
            elif hasattr(self.env, "ee_pose"):
                if arm_hint is not None:
                    try:
                        ee_now, _, q_now = self.env.ee_pose(arm_hint)
                    except TypeError:
                        ee_now, _, q_now = self.env.ee_pose()
                else:
                    ee_now, _, q_now = self.env.ee_pose()
            else:
                ee_now = rec.get("ee_pos") if rec.get("ee_pos") is not None else np.zeros(3, dtype=np.float64)
                q_now = (
                    rec.get("ee_quat_wxyz")
                    if rec.get("ee_quat_wxyz") is not None
                    else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                )
            pos = rec.get("ee_pos") if not prefer_arm_ee else None
            quat = rec.get("ee_quat_wxyz") if not prefer_arm_ee else None
            ee_pos = np.asarray(ee_now if pos is None else pos, dtype=np.float64).reshape(3)
            ee_quat = np.asarray(q_now if quat is None else quat, dtype=np.float64).reshape(4)

        wrench_raw = rec.get("wrench_world", snap.get("wrench_world"))
        wrench_world = np.zeros(6, dtype=np.float64) if wrench_raw is None else np.asarray(wrench_raw, dtype=np.float64).reshape(6)
        cmd_torque = _vector(rec.get("cmd_torque"), dof)
        actuator_force = _vector(rec.get("actuator_force"), dof)

        sat_ratio = float(rec.get("torque_sat_ratio", 0.0) or 0.0)
        force_norm = float(rec.get("force_norm_n", snap.get("force_norm_n", 0.0)) or 0.0)
        force_world = None
        lean = getattr(self, "tool_contract", "clean") == "clean"
        if lean:
            if wrench_raw is None and rec.get("wrench_world_n_nm") is not None:
                wrench_raw = rec["wrench_world_n_nm"]
                wrench_world = np.asarray(wrench_raw, dtype=np.float64).reshape(6)
            force_world = rec.get("force_world_n", snap.get("force_world_n"))
            if rec.get("force_norm_n", snap.get("force_norm_n")) is None:
                if wrench_raw is not None:
                    force_norm = float(np.linalg.norm(wrench_world[:3]))
                elif force_world is not None:
                    force_norm = float(np.linalg.norm(force_world))
            if rec.get("actuator_force") is None and rec.get("actuator_force_nm") is not None:
                actuator_force = _vector(rec["actuator_force_nm"], dof)
            sat_ratio = float(rec.get("torque_saturation_ratio", sat_ratio))

        contacts_raw = rec.get("contacts") if isinstance(rec.get("contacts"), dict) else {}
        contacts = {
            "min_link_clearance_m": contacts_raw.get("min_link_clearance_m"),
            "obstacle_contacts": list(contacts_raw.get("obstacle_contacts") or ()),
            "arm_table_contacts": list(contacts_raw.get("arm_table_contacts") or ()),
        }
        wiped_count = int(rec.get("wiped_count", 0) or 0)
        raw_checker_err = rec.get("checker_error") or snap.get("checker_error")
        if raw_checker_err and not self._checker_error:
            self._checker_error = str(raw_checker_err)
        task_success = False
        if self._current_checker_error() is None:
            env_success = self.env.task_success() if hasattr(self.env, "task_success") else False
            task_success = bool(rec.get("task_success", snap.get("task_success", env_success)))
        gripper_w = rec.get("gripper_width_m", snap.get("gripper_width_m"))
        if gripper_w is None:
            gripper_w = float("nan")
            if hasattr(self.env, "gripper_width_m"):
                try:
                    gripper_w = float(self.env.gripper_width_m())
                except Exception:
                    pass
        ik_norm: dict[str, dict[str, Any]] | None = None
        raw_ik = rec.get("ik")
        def ik_entry(
            ok: Any, err: Any, pos_err_m: Any = None, ori_err_rad: Any = None
        ) -> dict[str, Any]:
            out_e: dict[str, Any] = {"ok": bool(ok), "err": None if err is None else round(float(err), 6)}
            if pos_err_m is not None and math.isfinite(float(pos_err_m)):
                out_e["pos_err_m"] = round(float(pos_err_m), 6)
            if ori_err_rad is not None and math.isfinite(float(ori_err_rad)):
                out_e["ori_err_rad"] = round(float(ori_err_rad), 6)
            return out_e

        if isinstance(raw_ik, dict) and raw_ik:
            ik_norm = {
                str(side): ik_entry(v.get("ok", False), v.get("err"), v.get("pos_err_m"), v.get("ori_err_rad"))
                for side, v in raw_ik.items() if isinstance(v, dict)
            }
        elif "ik_ok" in rec or "ik_err" in rec:
            arm = str(rec.get("arm") or getattr(self.env, "active_arm", None) or "arm")
            ik_norm = {"right" if arm == "dual" else arm: ik_entry(rec.get("ik_ok", False), rec.get("ik_err"))}
        raw_arm_forces = rec.get("arm_force_norm_n", snap.get("arm_force_norm_n"))
        arm_force_norm_n: dict[str, float] | None = None
        if isinstance(raw_arm_forces, dict) and raw_arm_forces:
            arm_force_norm_n = {
                str(k): float(v)
                for k, v in raw_arm_forces.items()
                if v is not None and math.isfinite(float(v))
            }
        raw_arm_fw = rec.get("arm_force_world_n", snap.get("arm_force_world_n"))
        arm_force_world_n: dict[str, list[float]] | None = None
        if isinstance(raw_arm_fw, dict) and raw_arm_fw:
            arm_force_world_n = {
                str(k): [float(x) for x in v[:3]]
                for k, v in raw_arm_fw.items()
                if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 3
            } or None
        ee_vel_raw = rec.get("ee_vel", snap.get("ee_vel"))
        ee_vel = None if ee_vel_raw is None else np.asarray(ee_vel_raw, dtype=np.float64).reshape(-1)
        if lean and rec.get("force_norm_n", snap.get("force_norm_n")) is None:
            if arm_force_norm_n:
                force_norm = max(arm_force_norm_n.values())
            elif arm_force_world_n:
                force_norm = max(float(np.linalg.norm(v)) for v in arm_force_world_n.values())
        return {
            "sim_time_s": float(sim_time_s),
            "q": q,
            "dq": dq,
            "ee_pos": ee_pos,
            "ee_quat_wxyz": ee_quat,
            "ee_vel": ee_vel,
            "wrench_world": wrench_world,
            "cmd_torque": cmd_torque,
            "actuator_force": actuator_force,
            "torque_sat_ratio": sat_ratio,
            "force_norm_n": force_norm,
            "arm_force_norm_n": arm_force_norm_n,
            "arm_force_world_n": arm_force_world_n,
            "contacts": contacts,
            "wiped_count": wiped_count,
            "task_success": task_success,
            "checker_error": str(raw_checker_err) if raw_checker_err else None,
            "gripper_width_m": float(gripper_w),
            "arms": rec.get("arms", snap.get("arms")),
            "ik": ik_norm,
            **({
                "has_wrench": bool(self._has_ft_sensor and wrench_raw is not None),
                "has_force_scalar": bool(
                    self._has_ft_sensor or arm_force_world_n or arm_force_norm_n
                ),
                "force_world_n": force_world,
                "gripper_target_width_m": rec.get("gripper_target_width_m", snap.get("gripper_target_width_m")),
                "gripper_pad_offset_m": rec.get("gripper_pad_offset_m", snap.get("gripper_pad_offset_m")),
            } if lean else {}),
        }

    def _init_episode_trace(self) -> None:
        for suffix, _, _ in _EPISODE_FIELDS.values():
            setattr(self, f"_buf_{suffix}", [])
        self._buf_task_success: list[bool] = []
        self._buf_gripper_width: list[float] = []
        # Cumulative robot-sensor safety counters exposed in ObservationV1.state / ExecuteResult.
        self._safety_force_transient_steps: int = 0
        self._safety_cur_force_streak: int = 0
        self._safety_max_force_streak: int = 0
        self._safety_cur_catastrophic_streak: int = 0
        self._safety_max_catastrophic_streak: int = 0
        self._safety_force_guard_steps: int = 0
        self._safety_force_peak_n: float = 0.0
        self._safety_obs_coll_steps: int = 0
        self._safety_arm_tbl_coll_steps: int = 0

    def _new_segment_trace(self) -> dict[str, list[Any]]:
        return {field: [] for field in _SEGMENT_FIELDS}

    def _save_episode_trace(self) -> None:
        dof = self._arm_dof
        wiped_mask = np.asarray(getattr(self.env, "wiped_mask", np.zeros(0, dtype=bool)), dtype=bool)
        marker_region = np.asarray(getattr(self.env, "marker_region", np.zeros(0, dtype=np.int32)), dtype=np.int32)
        checker_err = self._current_checker_error()
        final_ok = (
            False
            if checker_err is not None
            else (bool(self.env.task_success()) if hasattr(self.env, "task_success") else False)
        )
        series = {}
        for key, (suffix, dtype, width) in _EPISODE_FIELDS.items():
            buf = getattr(self, f"_buf_{suffix}")
            series[key] = (
                np.asarray(buf, dtype=dtype) if width is None or buf
                else np.zeros((0, dof if width == -1 else width))
            )
        np.savez_compressed(
            self._trace_path,
            **series,
            final_wiped_mask=wiped_mask.copy(),
            marker_region=marker_region.copy(),
            task_success_trace=np.asarray(self._buf_task_success, dtype=bool),
            final_task_success=np.asarray(final_ok, dtype=bool),
            checker_error=np.asarray(checker_err or "", dtype=np.str_),
            gripper_width_m=np.asarray(self._buf_gripper_width, dtype=np.float64),
        )

    def _save_segment_trace(self, seg_buffers: dict[str, list[Any]]) -> str:
        seg_trace_file = self.obs_dir / f"trace_{self._segment_index:04d}.npz"
        self._assert_no_symlink_under(self.workspace_dir, seg_trace_file)
        np.savez_compressed(
            seg_trace_file,
            **{
                ("t" if field == "t" else source): np.asarray(seg_buffers.get(field, ()), dtype=np.float64)
                for field, source in _SEGMENT_FIELDS.items()
            },
            obstacle_collision=np.asarray(seg_buffers.get("obstacle_collision", ()), dtype=bool),
            arm_table_collision=np.asarray(seg_buffers.get("arm_table_collision", ()), dtype=bool),
        )
        # Also atomically publish robot-only proprioceptive trace to <desk>/robot/last_segment_trace.npz (0 wire tokens).
        self._save_last_segment_trace_atomic(seg_buffers)
        return str(seg_trace_file.relative_to(self.workspace_dir))

    def _save_v3_segment_trace(
        self, buffers: dict[str, list[Any]], result: ExecuteResult, segment: int,
    ) -> str:
        trace_file = self.obs_dir / f"trace_{segment:04d}.npz"
        arrays = {
            source: np.asarray(buffers[field], dtype=np.float64)
            for field, source in _SEGMENT_FIELDS.items()
            if source != "torque_sat_ratio"
        }
        arrays["controller_mode"] = np.asarray(buffers["controller_mode"])
        for field in ("wrench_measured", "force_measured"):
            arrays[field] = np.asarray(buffers[field], dtype=bool)
        ticks = buffers["v3_ticks"]
        for key, example in {key: value for tick in ticks for key, value in tick.items()}.items():
            missing = np.full_like(example, np.nan)
            arrays[key] = np.stack([tick.get(key, missing) for tick in ticks])
        raw_summary = result.model_dump(mode="json", exclude_none=True, exclude={"observation", "trace_path"})
        summary: dict[str, Any] = {
            "step": result.observation.step,
            "steps_executed": result.steps_executed,
            "sim_time_start_s": result.sim_time_start_s,
            "sim_time_end_s": result.sim_time_end_s,
            "stop_trigger": result.stop_trigger,
            "waypoints_completed": result.waypoints_completed,
            "episode_safety": result.observation.state["episode_safety"],
        }
        for key in (
            "tolerance_checked", "ee_pos_residual_m", "ee_pos_residual_norm_m",
            "ee_ori_residual_rad", "q_residual_norm_rad", "arm_residuals",
            "guard_events", "ik_status", "policy_info", "error",
        ):
            if key in raw_summary:
                summary[key] = raw_summary[key]
        if self._has_ft_sensor or bool(np.any(arrays["force_measured"])):
            for key in ("force_mean_n", "force_peak_n", "peak_force_ee_pos_m", "peak_force_world_n", "final_force_world_n"):
                if key in raw_summary:
                    summary[key] = raw_summary[key]
        arrays["summary_json"] = np.asarray(json.dumps(_sanitize_negative_zero(summary), allow_nan=False))
        self._publish_v3_artifact(trace_file, lambda path: np.savez_compressed(path, **arrays), immutable=True)
        self._save_last_segment_trace_atomic(buffers)
        return trace_file.relative_to(self.workspace_dir).as_posix()

    def _save_last_segment_trace_atomic(self, seg_buffers: dict[str, list[Any]]) -> None:
        robot_dir = self.workspace_dir / "robot"
        target_file = robot_dir / "last_segment_trace.npz"
        self._assert_no_symlink_under(self.workspace_dir, robot_dir)
        self._assert_no_symlink_under(self.workspace_dir, target_file)
        robot_dir.mkdir(parents=True, exist_ok=True)
        n = len(seg_buffers.get("t") or ())
        dof = int(getattr(self, "_arm_dof", 7))
        t_arr = np.asarray(seg_buffers.get("t") or (), dtype=np.float64).reshape(n)
        q_arr = np.asarray(seg_buffers["q"], dtype=np.float64) if n else np.zeros((0, dof), dtype=np.float64)
        dq_arr = np.asarray(seg_buffers["dq"], dtype=np.float64) if n else np.zeros((0, dof), dtype=np.float64)
        ee_pos = np.asarray(seg_buffers["ee"], dtype=np.float64) if n else np.zeros((0, 3), dtype=np.float64)
        ee_quat = np.asarray(seg_buffers["ee_quat"], dtype=np.float64) if n else np.zeros((0, 4), dtype=np.float64)
        gw_raw = np.asarray(seg_buffers.get("gripper_width") or (), dtype=np.float64)
        if gw_raw.size == n:
            gw_arr = gw_raw.reshape(n)
            if not getattr(self.env, "has_gripper", False):
                gw_arr = np.where(np.isfinite(gw_arr), gw_arr, 0.0)
        else:
            gw_arr = np.zeros(n, dtype=np.float64)
        wrench = np.asarray(seg_buffers["wrench"], dtype=np.float64) if n else np.zeros((0, 6), dtype=np.float64)
        force_world = (
            wrench[:, :3]
            if (n and wrench.ndim == 2 and wrench.shape[1] >= 3)
            else np.zeros((n, 3), dtype=np.float64)
        )
        if n and (not getattr(self, "_has_ft_sensor", False) or not bool(np.any(force_world))):
            arm_fw_raw = seg_buffers.get("arm_force_world")
            if arm_fw_raw and len(arm_fw_raw) == n:
                arm_fw_arr = np.asarray(arm_fw_raw, dtype=np.float64)
                if arm_fw_arr.shape == (n, 3) and bool(np.any(arm_fw_arr)):
                    force_world = arm_fw_arr
            else:
                arm_fw_dicts = seg_buffers.get("arm_force_world_n")
                if arm_fw_dicts and len(arm_fw_dicts) == n:
                    resolved = np.vstack(
                        [self._resolve_arm_force_world_3d(entry) for entry in arm_fw_dicts]
                    )
                    if resolved.shape == (n, 3) and bool(np.any(resolved)):
                        force_world = resolved
        tau_cmd = (
            np.asarray(seg_buffers["cmd_tau"], dtype=np.float64)
            if (n and getattr(self, "_supports_direct_torque", False))
            else np.zeros((n, dof), dtype=np.float64)
        )
        fd, tmp_name = tempfile.mkstemp(prefix=".last_segment_trace.", suffix=".npz", dir=str(robot_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez_compressed(
                    fh,
                    t=t_arr,
                    q=q_arr,
                    dq=dq_arr,
                    ee_pos=ee_pos,
                    ee_quat=ee_quat,
                    gripper_width=gw_arr,
                    force_world=force_world,
                    tau_cmd=tau_cmd,
                )
            os.chmod(tmp_path, 0o644)
            if getattr(self, "episode_uid", None) is not None and os.geteuid() == 0:
                os.chown(tmp_path, int(self.episode_uid), int(self.episode_uid), follow_symlinks=False)
            os.replace(tmp_path, target_file)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
