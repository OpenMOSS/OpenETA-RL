"""Non-interfering multi-camera H.264 MP4 recorder sharing the camera lock."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

CAM_ORDER = ("external", "wrist", "auxiliary")


def _spawn_ffmpeg(path: Path, width: int, height: int, fps: float) -> subprocess.Popen[bytes]:
    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)


class TriCamRecorder:
    """Background RGB video recorder that never blocks live ``observe()`` calls."""

    def __init__(self, cameras: Any, out_dir: str | Path, fps: float = 10.0) -> None:
        self.cameras = cameras
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._stop = threading.Event()
        self._started = time.monotonic()
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        self._tricam_proc: subprocess.Popen[bytes] | None = None
        self._tricam_order: list[str] = []
        self._last_tiles: dict[str, np.ndarray] = {}
        self.frames_written = 0
        self.errors: list[str] = []
        self._thread = threading.Thread(
            target=self._loop, name="tricam-recorder", daemon=True
        )
        self._thread.start()

    def _ensure_writers(self, bgr_frames: dict[str, np.ndarray]) -> None:
        for name, frame in bgr_frames.items():
            if name not in self._procs:
                h, w = frame.shape[:2]
                self._sizes[name] = (w, h)
                self._procs[name] = _spawn_ffmpeg(
                    self.out_dir / f"{name}.mp4", w, h, self.fps
                )
        if self._tricam_proc is None and bgr_frames:
            all_known = list(getattr(self.cameras, "cameras", {}).keys()) or list(bgr_frames.keys())
            ordered = [k for k in CAM_ORDER if k in all_known] + [k for k in all_known if k not in CAM_ORDER]
            self._tricam_order = ordered
            self._tricam_proc = _spawn_ffmpeg(
                self.out_dir / "tricam.mp4", 640 * len(self._tricam_order), 360, self.fps
            )

    def _write_frames(self, bgr_frames: dict[str, np.ndarray], elapsed_s: float) -> None:
        self._ensure_writers(bgr_frames)
        for name, frame in bgr_frames.items():
            proc = self._procs.get(name)
            if proc is not None and proc.stdin is not None:
                w, h = self._sizes[name]
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h))
                proc.stdin.write(frame.tobytes())
        if self._tricam_proc is not None and self._tricam_proc.stdin is not None:
            tiles = []
            for name in self._tricam_order:
                if name in bgr_frames:
                    tile = cv2.resize(bgr_frames[name], (640, 360))
                    self._last_tiles[name] = tile
                elif name in self._last_tiles:
                    tile = self._last_tiles[name].copy()
                else:
                    tile = np.zeros((360, 640, 3), dtype=np.uint8)
                tile = tile.copy()
                cv2.putText(
                    tile,
                    f"{name}  t={elapsed_s:.1f}s",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                tiles.append(tile)
            composite = np.concatenate(tiles, axis=1)
            self._tricam_proc.stdin.write(composite.tobytes())
        self.frames_written += 1

    def _loop(self) -> None:
        import pyzed.sl as sl

        rt = sl.RuntimeParameters()
        rt.enable_depth = False
        interval = 1.0 / max(1.0, self.fps)
        mat = sl.Mat()
        while not self._stop.is_set():
            tick = time.monotonic()
            bgr_frames: dict[str, np.ndarray] = {}
            acquired = self.cameras._camera_lock.acquire(blocking=False)
            if acquired:
                try:
                    for name, (_, camera) in self.cameras.cameras.items():
                        if camera.grab(rt) != sl.ERROR_CODE.SUCCESS:
                            continue
                        if camera.retrieve_image(mat, sl.VIEW.LEFT) != sl.ERROR_CODE.SUCCESS:
                            continue
                        bgr_frames[name] = np.ascontiguousarray(mat.get_data()[:, :, :3])
                except Exception as exc:
                    if len(self.errors) < 20:
                        self.errors.append(f"grab: {type(exc).__name__}: {exc}")
                finally:
                    self.cameras._camera_lock.release()
            if bgr_frames:
                try:
                    self._write_frames(bgr_frames, time.monotonic() - self._started)
                except Exception as exc:
                    if len(self.errors) < 20:
                        self.errors.append(f"write: {type(exc).__name__}: {exc}")
            sleep_s = interval - (time.monotonic() - tick)
            if sleep_s > 0:
                self._stop.wait(sleep_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=8.0)
        all_procs = list(self._procs.items())
        if self._tricam_proc is not None:
            all_procs.append(("tricam", self._tricam_proc))
        for name, proc in all_procs:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.wait(timeout=15.0)
            except Exception as exc:
                self.errors.append(f"close-{name}: {type(exc).__name__}: {exc}")
                try:
                    proc.kill()
                except Exception:
                    pass
        meta = {
            "fps": self.fps,
            "frames_written": self.frames_written,
            "elapsed_s": round(time.monotonic() - self._started, 2),
            "files": sorted(p.name for p in self.out_dir.glob("*.mp4")),
            "errors": self.errors,
        }
        try:
            (self.out_dir / "recording.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
        return meta
