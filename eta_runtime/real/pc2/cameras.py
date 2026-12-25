"""Calibrated 3-camera ZED RGB-D provider for PC2 real-robot runtime.

Loads per-camera extrinsics from a DROID-format ``calibration_info.json``,
computes live wrist ``camera_to_world`` transforms from ``NucControlClient`` EEF
telemetry, and produces calibrated ``pixel_origin="center"`` RGB-D frames in
the robot base frame alongside optional multi-camera MP4 recording.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from eta_runtime.control_v1.control_math import pose_to_matrix

DEFAULT_PC2_CONFIG = Path(os.environ.get("ETA_PC2_CONFIG", "configs/pc2.json"))
LOCK_PATH = os.environ.get("ETA_CAMERA_LOCK_PATH", "/tmp/eta-real-cameras.lock")


def _pose6_to_matrix(pose6: Sequence[float]) -> np.ndarray:
    """Convert [x, y, z, rx, ry, rz] (extrinsic XYZ Euler rad) to 4x4 SE(3)."""
    p = np.asarray(pose6, dtype=np.float64).reshape(6)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", p[3:]).as_matrix()
    T[:3, 3] = p[:3]
    return T


class LabZedCameraProvider:
    """Thread-safe 3-camera ZED provider for ``RealRobotBackend`` + optional MP4 recorder."""

    def __init__(
        self,
        *,
        state_fn: Callable[[], dict[str, Any]],
        pc2_config_path: str | Path = DEFAULT_PC2_CONFIG,
        record_video_dir: str | Path | None = None,
        record_fps: float = 10.0,
    ) -> None:
        self._state_fn = state_fn
        self._cfg = json.loads(Path(pc2_config_path).read_text(encoding="utf-8"))
        self._record_video_dir = Path(record_video_dir) if record_video_dir is not None else None
        self._record_fps = float(record_fps)

        self._stack = ExitStack()
        self._lock = threading.Lock()
        self._cameras: dict[str, Any] = {}
        self._intrinsics: dict[str, np.ndarray] = {}
        self._static_t_base_cam: dict[str, np.ndarray] = {}
        self._wrist_t_eef_cam: np.ndarray | None = None
        self._depth_mode_name: str = str(self._cfg.get("depth_mode", "NEURAL")).upper()
        self._depth_conf: int = int(self._cfg.get("depth_confidence_threshold", 90))
        self._depth_tex_conf: int = int(self._cfg.get("depth_texture_confidence_threshold", 100))
        self._depth_median_frames: int = max(1, int(self._cfg.get("depth_median_frames", 1)))
        self._wrist_depth_scale: float = float(self._cfg.get("wrist_depth_scale", 1.0))
        self._recorder: Any = None
        self._opened = False

    def open(self) -> None:
        if self._opened:
            return
        import pyzed.sl as sl

        # Acquire shared camera lock so concurrent preview/eval tools never race on ZED USB handles.
        fd = os.open(LOCK_PATH, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        self._stack.callback(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        calib = json.loads(Path(self._cfg["calibration"]).read_text(encoding="utf-8"))
        cam_specs = [
            ("external", int(self._cfg["external_serial"])),
            ("auxiliary", int(self._cfg["auxiliary_serial"])),
            ("wrist", int(self._cfg["wrist_serial"])),
        ]

        depth_mode_enum = getattr(sl.DEPTH_MODE, self._depth_mode_name, sl.DEPTH_MODE.NEURAL)
        for name, serial in cam_specs:
            key = f"{serial}_left"
            if key not in calib:
                raise KeyError(f"Calibration entry {key!r} missing in {self._cfg['calibration']}")
            pose6 = calib[key]["pose"]
            if name == "wrist":
                self._wrist_t_eef_cam = _pose6_to_matrix(pose6)
            else:
                self._static_t_base_cam[name] = _pose6_to_matrix(pose6)

            cam = sl.Camera()
            init = sl.InitParameters()
            init.set_from_serial_number(serial)
            init.camera_resolution = sl.RESOLUTION.HD720
            init.camera_fps = 15
            init.coordinate_units = sl.UNIT.METER
            init.depth_mode = depth_mode_enum
            init.depth_minimum_distance = 0.20 if name == "wrist" else 0.30
            init.depth_maximum_distance = 2.0 if name == "wrist" else 3.0
            init.sensors_required = False
            init.sdk_verbose = 0

            err = cam.open(init)
            if err != sl.ERROR_CODE.SUCCESS:
                time.sleep(1.0)
                err = cam.open(init)
            if err != sl.ERROR_CODE.SUCCESS:
                self.close()
                raise RuntimeError(f"Failed to open ZED camera {name} (S/N {serial}): {err}")
            self._stack.callback(cam.close)
            self._cameras[name] = cam

            info = cam.get_camera_information().camera_configuration
            k = info.calibration_parameters.left_cam
            self._intrinsics[name] = np.array(
                [[k.fx, 0.0, k.cx], [0.0, k.fy, k.cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )

        self._opened = True
        if self._record_video_dir is not None:
            try:
                self._start_recorder()
            except Exception:
                self.close()
                raise

    def _start_recorder(self) -> None:
        """Start optional background 3-camera MP4 recorder."""
        from .video_recorder import TriCamRecorder

        wrapper = SimpleNamespace(
            cameras={
                name: (int(self._cfg[f"{name}_serial"]), cam)
                for name, cam in self._cameras.items()
            },
            _camera_lock=self._lock,
        )
        self._recorder = TriCamRecorder(wrapper, self._record_video_dir, fps=self._record_fps)
        self._stack.callback(self._recorder.stop)

    def close(self) -> None:
        self._opened = False
        self._stack.close()
        self._cameras.clear()

    def _grab_one(self, name: str) -> tuple[np.ndarray, np.ndarray, int]:
        import pyzed.sl as sl

        cam = self._cameras[name]
        rt = sl.RuntimeParameters()
        rt.confidence_threshold = self._depth_conf
        rt.texture_confidence_threshold = self._depth_tex_conf

        rgb_mat = sl.Mat()
        depth_mat = sl.Mat()
        depth_stack: list[np.ndarray] = []
        last_rgb: np.ndarray | None = None
        last_ts = 0

        for _ in range(self._depth_median_frames):
            err = cam.grab(rt)
            if err != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"ZED grab failed for {name}: {err}")
            if cam.retrieve_image(rgb_mat, sl.VIEW.LEFT) != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"ZED retrieve_image failed for {name}")
            if cam.retrieve_measure(depth_mat, sl.MEASURE.DEPTH) != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"ZED retrieve_measure failed for {name}")
            last_rgb = rgb_mat.get_data()[:, :, [2, 1, 0]].copy()
            d = depth_mat.get_data().astype(np.float32, copy=True)
            if name == "wrist" and self._wrist_depth_scale != 1.0:
                d *= np.float32(self._wrist_depth_scale)
            depth_stack.append(d)
            last_ts = int(cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds())

        assert last_rgb is not None
        if len(depth_stack) == 1:
            depth = depth_stack[0]
        else:
            arr = np.stack(depth_stack, axis=0)
            valid = np.isfinite(arr) & (arr > 0.0)
            with np.errstate(all="ignore"):
                depth = np.nanmedian(np.where(valid, arr, np.nan), axis=0).astype(np.float32)
        return last_rgb, depth, last_ts

    def __call__(self, camera_names: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
        if not self._opened:
            self.open()
        names = list(self._cameras.keys()) if camera_names is None else [str(c) for c in camera_names]
        for c in names:
            if c not in self._cameras:
                raise ValueError(f"Unknown camera {c!r}; available={sorted(self._cameras)}")

        with self._lock:
            grabbed: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
            wrist_st_before: dict[str, Any] | None = None
            wrist_st_after: dict[str, Any] | None = None
            for name in names:
                if name == "wrist":
                    wrist_st_before = self._state_fn()
                    grabbed[name] = self._grab_one(name)
                    wrist_st_after = self._state_fn()
                else:
                    grabbed[name] = self._grab_one(name)

        T_base_eef: np.ndarray | None = None
        wrist_shift_m = 0.0
        if wrist_st_after is not None and wrist_st_before is not None:
            p_ee = np.asarray(wrist_st_after["ee_pos_m"], dtype=np.float64)
            q_ee = np.asarray(wrist_st_after["ee_quat_wxyz"], dtype=np.float64)
            T_base_eef = pose_to_matrix(p_ee, q_ee)
            p_before = np.asarray(wrist_st_before["ee_pos_m"], dtype=np.float64)
            wrist_shift_m = float(np.linalg.norm(p_ee - p_before))

        out: dict[str, dict[str, Any]] = {}
        for name in names:
            rgb, depth, ts_ns = grabbed[name]
            if name == "wrist":
                assert self._wrist_t_eef_cam is not None and T_base_eef is not None
                T_c2w = T_base_eef @ self._wrist_t_eef_cam
                mounted_on = "fr3_hand_tcp"
                near_m, far_m = 0.20, 2.0
                shift_m = round(wrist_shift_m, 5)
                pose_stale = wrist_shift_m > 0.005
            else:
                T_c2w = self._static_t_base_cam[name]
                mounted_on = "world"
                near_m, far_m = 0.30, 3.0
                shift_m = 0.0
                pose_stale = False
            out[name] = {
                "rgb": rgb,
                "depth": depth,
                "intrinsic": self._intrinsics[name],
                "camera_to_world": T_c2w,
                "near_m": near_m,
                "far_m": far_m,
                "mounted_on": mounted_on,
                "pixel_origin": "center",
                "camera_frame_target": "base",
                "t_capture_ns": ts_ns,
                "ee_shift_during_capture_m": shift_m,
                "wrist_pose_stale": pose_stale,
            }
        return out
