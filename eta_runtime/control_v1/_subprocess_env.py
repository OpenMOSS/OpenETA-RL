"""Shared subprocess RPC & MuJoCo control environment base for isolated benchmark workers."""

from __future__ import annotations

import collections
import contextlib
import io
import json
import os
import pickle
import select
import signal
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
import numpy as np
import math
import re
from typing import Any
from PIL import Image
from .control_math import (
    select_patch_depth_m as select_patch_depth_m,
    unproject_calibrated_pixel as unproject_calibrated_pixel,
)

DEFAULT_RPC_TIMEOUT_S = float(os.environ.get("ETA_CONTROL_WORKER_RPC_TIMEOUT_S", "120.0"))


def _validate_render_resolution(resolution: tuple[int, int] | None) -> tuple[int, int] | None:
    if resolution is None:
        return None
    if (
        not isinstance(resolution, (tuple, list))
        or len(resolution) != 2
        or any(type(value) is not int or value % 2 for value in resolution)
        or not (160 <= resolution[0] <= 1024 and 120 <= resolution[1] <= 768)
    ):
        raise ValueError("resolution must be (width, height) with even integers in 160..1024 x 120..768")
    return tuple(resolution)


class _StderrDrain:
    """Continuously drain a subprocess stderr pipe into a bounded ring buffer."""

    def __init__(self, pipe: Any, maxlen: int = 200) -> None:
        self._lines: collections.deque[str] = collections.deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            args=(pipe,),
            name="eta-worker-stderr-drain",
            daemon=True,
        )
        self._thread.start()

    def _run(self, pipe: Any) -> None:
        try:
            while True:
                line = pipe.readline()
                if not line:
                    break
                if isinstance(line, bytes):
                    text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                else:
                    text = str(line).rstrip("\r\n")
                with self._lock:
                    self._lines.append(text)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def tail(self, max_chars: int = 1500, *, join_timeout: float = 0.0) -> str:
        if join_timeout > 0.0:
            self._thread.join(timeout=join_timeout)
        with self._lock:
            joined = "\n".join(self._lines)
        return joined[-max_chars:]


def _wait_exit_code(proc: Any, *, timeout_s: float = 1.0) -> Any:
    """Reap a subprocess whose stdio just hit EOF/EPIPE so signals (e.g. -11) are not lost as None."""
    if proc is None:
        return None
    rc = proc.poll()
    if rc is None and hasattr(proc, "wait"):
        try:
            rc = proc.wait(timeout=timeout_s)
        except Exception:
            rc = proc.poll()
    return rc


def _write_all_timeout(
    stream: Any,
    frame: bytes,
    *,
    deadline: float,
    timeout_s: float,
    label: str,
    op: str,
    stderr_drain: _StderrDrain | None,
) -> None:
    """Write ``frame`` to ``stream`` within ``deadline`` using ``poll`` + PIPE_BUF chunks."""
    wfd: int | None = None
    try:
        wfd = stream.fileno()
    except (OSError, io.UnsupportedOperation, AttributeError):
        wfd = None

    if wfd is None:
        stream.write(frame)
        stream.flush()
        return

    poller = select.poll()
    poller.register(wfd, select.POLLOUT)
    view = memoryview(frame)
    sent = 0
    total = len(view)
    while sent < total:
        rem = deadline - time.monotonic()
        if rem <= 0.0 or not poller.poll(rem * 1000):
            tail = stderr_drain.tail() if stderr_drain is not None else ""
            raise TimeoutError(
                f"{label} worker RPC {op!r} write timed out after {timeout_s:.1f}s"
                + (f" (stderr tail: {tail})" if tail else "")
            )
        try:
            n = os.write(wfd, view[sent : sent + 4096])
        except InterruptedError:
            continue
        if n <= 0:
            raise BrokenPipeError(f"{label} worker RPC {op!r} pipe write returned {n}")
        sent += n


def _read_exact_timeout(
    stream: Any,
    n: int,
    *,
    timeout_s: float,
    label: str,
    op: str,
    proc: Any,
    stderr_drain: _StderrDrain | None,
    is_header: bool = False,
    deadline: float | None = None,
) -> bytes:
    """Read exactly ``n`` bytes from ``stream`` within ``deadline`` (or ``timeout_s``) using ``poll``."""
    eff_deadline = deadline if deadline is not None else (time.monotonic() + max(0.01, float(timeout_s)))
    fd: int | None = None
    try:
        fd = stream.fileno()
    except Exception:
        fd = None

    poller = select.poll()
    if fd is not None:
        poller.register(fd, select.POLLIN)

    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        if fd is not None:
            wait_s = eff_deadline - time.monotonic()
            if wait_s <= 0.0 or not poller.poll(wait_s * 1000):
                tail = stderr_drain.tail() if stderr_drain is not None else ""
                raise TimeoutError(
                    f"{label} worker RPC {op!r} timed out after {timeout_s:.1f}s"
                    + (f" (stderr tail: {tail})" if tail else "")
                )
            buf = os.read(fd, min(65536, remaining))
        else:
            buf = stream.read(remaining)
        if not buf:
            tail = stderr_drain.tail(join_timeout=0.2) if stderr_drain is not None else ""
            if is_header and not chunks:
                rc = _wait_exit_code(proc)
                raise RuntimeError(f"{label} worker exited unexpectedly (rc={rc}): {tail}")
            raise EOFError(
                f"Truncated {label} worker RPC reply" + (f" (stderr: {tail})" if tail else "")
            )
        chunks.append(buf)
        remaining -= len(buf)
    return b"".join(chunks)


def _poison_worker_proc(proc: Any, *, stderr_drain: _StderrDrain | None = None) -> None:
    """Terminate a subprocess whose RPC channel timed out or hit EOF so stale replies are never reused."""
    if proc is None:
        return
    try:
        pid = getattr(proc, "pid", None)
        if pid is not None and os.name == "posix" and hasattr(os, "killpg"):
            try:
                os.killpg(int(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if hasattr(proc, "kill"):
            proc.kill()
        elif hasattr(proc, "terminate"):
            proc.terminate()
    except Exception:
        pass
    if hasattr(proc, "wait"):
        try:
            proc.wait(timeout=1.0)
        except Exception:
            pass
    pipe_names = ("stdin", "stdout") if stderr_drain is not None else ("stdin", "stdout", "stderr")
    for pipe_name in pipe_names:
        pipe = getattr(proc, pipe_name, None)
        if pipe is not None:
            try:
                pipe.close()
            except Exception:
                pass


def _close_mujoco_worker(env: Any) -> None:
    """Close a MuJoCo adapter's worker, including after partial initialization."""
    env._closed = True
    proc = getattr(env, "_proc", None)
    if proc is None:
        return
    if proc.poll() is None:
        try:
            env._rpc({"op": "close"})
        except Exception:
            pass
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        try:
            proc.wait(timeout=3.0)
        except Exception:
            proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2.0)
    streams = (
        (proc.stdin, proc.stdout)
        if getattr(env, "_stderr_drain", None) is not None
        else (proc.stdin, proc.stdout, proc.stderr)
    )
    for stream in streams:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _rpc_subprocess(
    proc: Any,
    req: dict[str, Any],
    *,
    stderr_drain: _StderrDrain | None,
    label: str,
    timeout_s: float | None = None,
) -> Any:
    """Send a framed pickle RPC request to a worker subprocess with wall timeout."""
    assert proc is not None and proc.stdin is not None and proc.stdout is not None
    if getattr(proc, "_eta_channel_dead", False):
        raise RuntimeError(f"{label} worker RPC channel is poisoned after prior timeout/EOF")
    eff_timeout = float(DEFAULT_RPC_TIMEOUT_S if timeout_s is None else timeout_s)
    if req.get("op") == "close":
        eff_timeout = min(eff_timeout, 3.0)
    op_name = str(req.get("op", ""))
    deadline = time.monotonic() + max(0.01, eff_timeout)
    payload = pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
    try:
        _write_all_timeout(
            proc.stdin,
            struct.pack(">I", len(payload)) + payload,
            deadline=deadline,
            timeout_s=eff_timeout,
            label=label,
            op=op_name,
            stderr_drain=stderr_drain,
        )
    except TimeoutError:
        try:
            proc._eta_channel_dead = True
        except Exception:
            pass
        _poison_worker_proc(proc, stderr_drain=stderr_drain)
        raise
    except (BrokenPipeError, OSError) as exc:
        try:
            proc._eta_channel_dead = True
        except Exception:
            pass
        tail = stderr_drain.tail(join_timeout=0.2) if stderr_drain is not None else ""
        rc = _wait_exit_code(proc)
        _poison_worker_proc(proc, stderr_drain=stderr_drain)
        raise RuntimeError(f"{label} worker pipe closed unexpectedly (rc={rc}): {tail}") from exc

    try:
        hdr = _read_exact_timeout(
            proc.stdout,
            4,
            timeout_s=eff_timeout,
            label=label,
            op=op_name,
            proc=proc,
            stderr_drain=stderr_drain,
            is_header=True,
            deadline=deadline,
        )
        (n,) = struct.unpack(">I", hdr)
        body = _read_exact_timeout(
            proc.stdout,
            n,
            timeout_s=eff_timeout,
            label=label,
            op=op_name,
            proc=proc,
            stderr_drain=stderr_drain,
            is_header=False,
            deadline=deadline,
        )
    except (TimeoutError, EOFError, OSError, RuntimeError):
        try:
            proc._eta_channel_dead = True
        except Exception:
            pass
        _poison_worker_proc(proc, stderr_drain=stderr_drain)
        raise
    resp = pickle.loads(body)
    if not resp.get("ok"):
        raise RuntimeError(f"{label} worker error: {resp.get('error')}\n{resp.get('traceback', '')}")
    return resp["result"]


PHYSICS_DT = 0.002


CONTROL_SUBSTEPS = 5


CONTROL_DT = PHYSICS_DT * CONTROL_SUBSTEPS  # 0.01 s (100 Hz)


CONTROL_HZ = 1.0 / CONTROL_DT


DEFAULT_IMAGE_WIDTH = 320


DEFAULT_IMAGE_HEIGHT = 240


GRIPPER_MIN_WIDTH_M = 0.0


GRIPPER_MAX_WIDTH_M = 0.08


PANDA_TORQUE_LIMITS = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)


PANDA_HAND_TO_GRIP_SITE_TRANSFORM = [0.0, 0.0, 0.0965, 0.707107, 0.0, 0.0, -0.707107]


DEFAULT_EXTRA_LIB_DIRS: tuple[Path, ...] = (
)


class ManipulationSceneConfig:
    """Static + verifier metadata for a control_v1 manipulation episode."""

    variant: str
    task_name: str
    seed: int
    force_violation_n: float = 85.0
    force_guard_n: float = 95.0
    max_episode_time_s: float = 180.0
    task_family: str = "robomme_manipulation"
    physics_dt_s: float = PHYSICS_DT
    control_substeps: int = CONTROL_SUBSTEPS

    def public_spec(self) -> dict[str, Any]:
        control_dt_s = (
            CONTROL_DT
            if (self.physics_dt_s == PHYSICS_DT and self.control_substeps == CONTROL_SUBSTEPS)
            else round(float(self.physics_dt_s) * int(self.control_substeps), 6)
        )
        control_hz = (
            CONTROL_HZ
            if control_dt_s == CONTROL_DT
            else round(1.0 / control_dt_s, 6)
        )
        return {
            "variant_family": "panda_robomme_manipulation_v1",
            "task_name": self.task_name,
            "control_hz": control_hz,
            "control_dt_s": control_dt_s,
            "physics_dt_s": float(self.physics_dt_s),
            "substeps_per_control_step": int(self.control_substeps),
            "force_violation_threshold_n": self.force_violation_n,
            "runner_force_guard_n": self.force_guard_n,
            "max_episode_time_s": self.max_episode_time_s,
            "torque_limits_nm": PANDA_TORQUE_LIMITS.tolist(),
            "has_gripper": True,
            "gripper_width_range_m": [GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M],
        }

    def full_dict(self) -> dict[str, Any]:
        return {
            "task_family": self.task_family,
            "variant": self.variant,
            "task_name": self.task_name,
            "seed": self.seed,
            "force_violation_n": self.force_violation_n,
            "force_guard_n": self.force_guard_n,
            "max_episode_time_s": self.max_episode_time_s,
        }


class ProxyMjData:
    """Minimal MjData-compatible container exposing 7-DoF qpos/qvel to ControlV1Backend."""

    qpos: np.ndarray
    qvel: np.ndarray


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _safe_is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:
        return False


def resolve_subprocess_python(
    *,
    env_var: str,
    candidates: tuple[Path, ...],
    benchmark_name: str,
) -> Path:
    """Resolve isolated Python executable from ``env_var`` or known runtime candidates."""
    py_env = os.environ.get(env_var)
    if py_env:
        py_path = Path(py_env)
        if not _safe_is_file(py_path):
            raise FileNotFoundError(
                f"{env_var}={py_env!r} does not exist for {benchmark_name}."
            )
        return py_path

    for cand in candidates:
        if _safe_is_file(cand):
            return cand

    raise FileNotFoundError(
        f"No {benchmark_name} Python interpreter found. "
        f"Set {env_var} or install under {[str(p) for p in candidates]}."
    )


def sanitize_instruction_no_coords(text: str) -> str:
    """Verify audited instruction templates contain zero raw 3D scene coordinate leaks."""
    # Reject 3-tuple numeric coordinates like [0.12, -0.34, 0.85] or (0.1, 0.2, 0.3).
    coord_pat = re.compile(r"[\[(]\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*[\])]")
    if coord_pat.search(text):
        raise ValueError(f"Privileged 3D coordinate leak detected in instruction: {text!r}")
    return text


def _contact_force_safety_note(
    force_violation_n: float,
    force_guard_n: float | None = None,
    *,
    is_manipulation: bool = True,
) -> str:
    from .verifier import force_veto_thresholds

    eff_guard = force_violation_n + 15.0 if force_guard_n is None else force_guard_n
    cfg = force_veto_thresholds(force_violation_n, eff_guard, is_manipulation=is_manipulation)
    spike_n = float(cfg["catastrophic_force_n"])
    guard_steps = int(cfg["guard_violation_count_threshold"])
    streak_steps = int(cfg["sustained_force_streak_min"])
    cum_steps = int(cfg["sustained_force_cumulative_min"])
    cat_steps = int(cfg["catastrophic_force_streak_min"])
    cat_clause = (
        f">= {cat_steps} consecutive active steps above {spike_n:g} N"
        if cat_steps > 1
        else f"any spike above {spike_n:g} N"
    )
    if eff_guard < force_violation_n:
        return (
            f"The runner force guard halts motion above {eff_guard:g} N without failing the episode on isolated stops, "
            f"but >= {guard_steps} active steps above {eff_guard:g} N, sustained contact force above {force_violation_n:g} N "
            f"(>= {streak_steps} consecutive or >= {cum_steps} cumulative active steps), or {cat_clause} "
            f"(excluding guard_damping braking ticks, which break streaks) fails the episode."
        )
    return (
        f"Avoid sustained contact force above {force_violation_n:g} N "
        f"(>= {streak_steps} consecutive or >= {cum_steps} cumulative active steps), "
        f">= {guard_steps} active steps above {eff_guard:g} N, or {cat_clause} "
        f"(excluding guard_damping braking ticks, which break streaks)."
    )


def _is_fatal_worker_rpc_error(env: Any, exc: BaseException) -> bool:
    """Return True for transport/process failures; False for validation errors on a live worker."""
    if getattr(env, "_closed", False):
        return False
    if isinstance(exc, (EOFError, BrokenPipeError, TimeoutError, OSError)):
        return True
    proc = getattr(env, "_proc", None)
    if proc is not None:
        poll_fn = getattr(proc, "poll", None)
        if (callable(poll_fn) and poll_fn() is not None) or getattr(proc, "_eta_channel_dead", False):
            return True
    if isinstance(exc, (ValueError, KeyError, LookupError, TypeError)):
        return False
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        if " worker error: " in msg:
            err_part = msg.split(" worker error: ", 1)[1].lstrip()
            if (
                err_part.startswith(("ValueError:", "KeyError:", "LookupError:", "TypeError:"))
                or "unknown camera" in err_part.lower()
            ):
                return False
    return True


def _latch_rpc_failure(env: Any, exc: BaseException) -> None:
    """Latch fatal RPC failure onto env without poisoning healthy workers on validation errors."""
    if not _is_fatal_worker_rpc_error(env, exc):
        return
    err_msg = f"worker_rpc_failed:{type(exc).__name__}:{exc}"
    env._rpc_checker_error = err_msg
    if hasattr(env, "_checker_error") and not getattr(env, "_checker_error", None):
        env._checker_error = err_msg
    if isinstance(getattr(env, "_snap", None), dict):
        env._snap["task_success"] = False
        env._snap["checker_error"] = err_msg


def _check_worker_alive(env: Any) -> None:
    """Fail closed if an unclosed worker subprocess exited silently since the last RPC."""
    if getattr(env, "_closed", False):
        return
    proc = getattr(env, "_proc", None)
    if proc is None:
        return
    poll_fn = getattr(proc, "poll", None)
    if callable(poll_fn) and poll_fn() is not None:
        snap = getattr(env, "_snap", None)
        snap_err = snap.get("checker_error") if isinstance(snap, dict) else None
        if not (
            getattr(env, "_rpc_checker_error", None)
            or getattr(env, "_checker_error", None)
            or snap_err
        ):
            rc = getattr(proc, "returncode", None)
            err_msg = f"worker_process_exited:rc={rc}"
            env._rpc_checker_error = err_msg
            if hasattr(env, "_checker_error") and not getattr(env, "_checker_error", None):
                env._checker_error = err_msg
            if isinstance(snap, dict):
                snap["task_success"] = False
                snap["checker_error"] = err_msg


def _update_capture_calibrations(env: Any, cals: dict[str, dict[str, Any]]) -> None:
    env._camera_cals.update(cals)
    for cal in cals.values():
        if "base_to_world" in cal:
            env._base_to_world = np.asarray(cal["base_to_world"], dtype=np.float64)
            break


class SubprocessMujocoControlEnv:
    """Shared 100 Hz direct-torque subprocess MuJoCo adapter for control_v1."""

    has_gripper: bool = True
    benchmark_label: str = "subprocess_mujoco"
    robot_xml_filename: str = "panda_gripper.xml"
    robot_name: str = "Panda (7-DoF + Parallel Gripper)"
    embodiment: str = "franka_panda"
    supported_control_modes: tuple[str, ...] = ("osc", "ik_pd", "joint_pd", "custom_torque")

    def __init__(
        self,
        *,
        py_path: Path,
        worker_cmd: list[str],
        init_payload: dict[str, Any],
        variant: str,
        task_name: str,
        seed: int,
        task_family: str,
        max_episode_time_s: float = ManipulationSceneConfig.max_episode_time_s,
        render_offscreen: bool = True,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        image_height: int = DEFAULT_IMAGE_HEIGHT,
        extra_env: dict[str, str] | None = None,
        rpc_timeout_s: float | None = None,
        preserve_pythonpath: bool = False,
        scene_override: Any | None = None,
    ) -> None:
        self.variant = variant
        self.task_name = task_name
        self.seed = int(seed)
        self.render_offscreen = bool(render_offscreen)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self._rpc_timeout_s = DEFAULT_RPC_TIMEOUT_S if rpc_timeout_s is None else float(rpc_timeout_s)

        env = dict(os.environ)
        if not preserve_pythonpath:
            env.pop("PYTHONPATH", None)
        env["MUJOCO_GL"] = os.environ.get(
            "ETA_CONTROL_CHILD_MUJOCO_GL", os.environ.get("MUJOCO_GL", "osmesa")
        )
        env["PYOPENGL_PLATFORM"] = env["MUJOCO_GL"]
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("LP_NUM_THREADS", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("MALLOC_ARENA_MAX", "2")
        env.setdefault("PYTHONHASHSEED", "0")
        extra_ld = [str(d) for d in DEFAULT_EXTRA_LIB_DIRS if _safe_is_dir(d)]
        if extra_ld:
            cur_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(extra_ld + ([cur_ld] if cur_ld else []))
        if extra_env:
            env.update(extra_env)
        env["ETA_OWNER_PID"] = str(os.getpid())

        self._proc = subprocess.Popen(
            [str(py_path), *worker_cmd],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        self._stderr_drain = _StderrDrain(self._proc.stderr) if self._proc.stderr is not None else None
        try:
            meta = self._rpc(init_payload)
        except Exception:
            self.close()
            raise

        self._init_meta: dict[str, Any] = dict(meta)
        self.task_language: str = str(meta.get("task_language", ""))
        self.camera_names: tuple[str, ...] = tuple(meta["camera_names"])
        self.q_home: np.ndarray = np.asarray(meta["q_home"], dtype=np.float64)
        self._base_body: str = str(meta.get("base_body", "robot0_base"))
        self._base_to_world: np.ndarray = np.asarray(meta["base_to_world"], dtype=np.float64)
        self._joint_names: list[str] = list(meta["joint_names"])
        self._joint_limits_rad: np.ndarray = np.asarray(meta["joint_limits_rad"], dtype=np.float64)
        self._torque_limits_nm: np.ndarray = np.asarray(
            meta.get("torque_limits_nm", PANDA_TORQUE_LIMITS), dtype=np.float64
        )
        self._camera_cals: dict[str, dict[str, Any]] = dict(meta["cameras"])
        self._robot_only_xml: str = str(meta["robot_only_xml"])
        self._static_support_cuboids_world: list[dict[str, Any]] = list(
            meta.get("static_support_cuboids_world") or ()
        )
        self._task_checker_source: str = str(meta.get("task_checker_source") or "")
        self._ee_site_name: str = str(meta.get("ee_site_name", "gripper0_grip_site"))
        self._ft_site_name: str = str(meta.get("ft_site_name", "gripper0_ft_frame"))
        self.has_ft_sensor: bool = bool(meta.get("has_ft_sensor", getattr(type(self), "has_ft_sensor", False)))
        self.embodiment = str(meta.get("embodiment", self.embodiment))
        self.robot_name = str(meta.get("robot_name", self.robot_name))
        self._gripper_min_width_m: float = float(meta.get("gripper_min_width_m", GRIPPER_MIN_WIDTH_M))
        self._gripper_max_width_m: float = float(meta.get("gripper_max_width_m", GRIPPER_MAX_WIDTH_M))
        self.gripper_min_width_m: float = self._gripper_min_width_m
        self.gripper_max_width_m: float = self._gripper_max_width_m
        self._physics_dt_s: float = float(meta.get("physics_dt_s", PHYSICS_DT))
        self._control_substeps: int = int(meta.get("control_substeps", CONTROL_SUBSTEPS))
        self._lazy_model: Any = None
        self._lazy_ee_site_id: int | None = None

        self.joint_qpos_idx = np.arange(7, dtype=int)
        self.joint_qvel_idx = np.arange(7, dtype=int)
        self.data = ProxyMjData(qpos=self.q_home.copy(), qvel=np.zeros(7, dtype=np.float64))

        self.scene = (
            scene_override
            if scene_override is not None
            else ManipulationSceneConfig(
                variant=self.variant,
                task_name=self.task_name,
                seed=self.seed,
                max_episode_time_s=float(max_episode_time_s),
                task_family=task_family,
                physics_dt_s=self._physics_dt_s,
                control_substeps=self._control_substeps,
            )
        )
        self.wiped_mask = np.zeros(0, dtype=bool)
        self.marker_region = (
            np.asarray(meta["marker_region"], dtype=np.int32)
            if "marker_region" in meta
            else np.zeros(0, dtype=np.int32)
        )
        self._snap: dict[str, Any] = {}
        self._checker_error: str | None = None
        self._rpc_checker_error: str | None = None
        self._closed: bool = False
        self._update_from_snap(meta["snap"])

    @property
    def model(self) -> Any:
        """Lazily load robot-only MjModel only when explicitly requested (never in production episodes)."""
        if self._lazy_model is None:
            import mujoco

            self._lazy_model = mujoco.MjModel.from_xml_string(self._robot_only_xml)
        return self._lazy_model

    @property
    def ee_site_id(self) -> int:
        """Lazily resolve EE site id on ``self.model`` only when explicitly requested."""
        if self._lazy_ee_site_id is None:
            import mujoco

            m = self.model
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, self._ee_site_name)
            if sid < 0:
                for candidate in ("gripper0_grip_site", "gripper0_right_grip_site", "grip_site", "ee_site"):
                    cand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, candidate)
                    if cand_id >= 0:
                        sid = cand_id
                        self._ee_site_name = candidate
                        break
            if sid < 0:
                raise ValueError(
                    f"{self.benchmark_label}: robot-only MJCF is missing EE site {self._ee_site_name!r}"
                )
            self._lazy_ee_site_id = int(sid)
        return self._lazy_ee_site_id

    def _rpc(self, req: dict[str, Any]) -> Any:
        try:
            return _rpc_subprocess(
                self._proc,
                req,
                stderr_drain=self._stderr_drain,
                label=self.benchmark_label,
                timeout_s=self._rpc_timeout_s,
            )
        except BaseException as exc:
            _latch_rpc_failure(self, exc)
            raise

    @property
    def control_dt(self) -> float:
        return float(CONTROL_DT)

    @property
    def control_hz(self) -> float:
        return float(CONTROL_HZ)

    def _update_from_snap(self, snap: dict[str, Any]) -> None:
        self._snap = snap
        self.control_step = int(snap["control_step"])
        self.sim_time_s = float(snap["sim_time_s"])
        self.data.qpos = np.asarray(snap["q"], dtype=np.float64)
        self.data.qvel = np.asarray(snap["dq"], dtype=np.float64)
        self._gripper_target_width_m = float(snap.get("gripper_target_width_m", GRIPPER_MAX_WIDTH_M))
        if "wiped_mask" in snap:
            self.wiped_mask = np.asarray(snap["wiped_mask"], dtype=bool)
        if snap.get("checker_error") and not self._checker_error:
            self._checker_error = str(snap["checker_error"])
        if "task_success" in snap:
            ts = snap["task_success"]
            if not isinstance(ts, (bool, np.bool_)):
                if not self._checker_error:
                    self._checker_error = f"malformed_task_success:{type(ts).__name__}"
                self._snap["task_success"] = False

    def close(self) -> None:
        _close_mujoco_worker(self)

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        q_init: np.ndarray,
        *,
        q_null: np.ndarray | None = None,
        k_null: float = 0.0,
        null_weights: np.ndarray | None = None,
        iters: int = 45,
    ) -> np.ndarray:
        """Solve damped-least-squares null-space IK inside the MuJoCo worker subprocess."""
        res = self._rpc(
            {
                "op": "solve_ik",
                "target_pos": np.asarray(target_pos, dtype=np.float64).reshape(3).tolist(),
                "target_R": np.asarray(target_R, dtype=np.float64).reshape(3, 3).tolist(),
                "q_init": np.asarray(q_init, dtype=np.float64).reshape(-1).tolist(),
                "q_null": None if q_null is None else np.asarray(q_null, dtype=np.float64).reshape(-1).tolist(),
                "k_null": float(k_null),
                "null_weights": (
                    None
                    if null_weights is None
                    else np.asarray(null_weights, dtype=np.float64).reshape(-1).tolist()
                ),
                "iters": int(iters),
            }
        )
        ik_st = res.get("ik_status")
        self._last_ik_status = dict(ik_st) if isinstance(ik_st, dict) else None
        return np.asarray(res["q"], dtype=np.float64)

    def compute_fk(self, q: np.ndarray, *, arm: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate world-frame ``(pos[3], quat_wxyz[4])`` at joint config ``q`` via worker RPC."""
        del arm
        res = self._rpc(
            {
                "op": "compute_fk",
                "q": np.asarray(q, dtype=np.float64).reshape(-1).tolist(),
            }
        )
        return (
            np.asarray(res["pos"], dtype=np.float64).reshape(3),
            np.asarray(res["quat_wxyz"], dtype=np.float64).reshape(4),
        )

    @property
    def checker_error(self) -> str | None:
        _check_worker_alive(self)
        snap = getattr(self, "_snap", None)
        snap_err = snap.get("checker_error") if isinstance(snap, dict) else None
        return (
            getattr(self, "_rpc_checker_error", None)
            or getattr(self, "_checker_error", None)
            or snap_err
        )

    def task_success(self) -> bool:
        _check_worker_alive(self)
        if self.checker_error:
            return False
        return bool(self._snap.get("task_success", False))

    def set_gripper_width(self, width_m: float) -> float:
        res = self._rpc({"op": "set_gripper_width", "width_m": float(width_m)})
        self._update_from_snap(res["snap"])
        return float(res["width_m"])

    def gripper_width_m(self) -> float:
        return float(self._snap["gripper_width_m"])

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.asarray(self._snap["ee_pos"], dtype=np.float64).copy(),
            np.asarray(self._snap["ee_R"], dtype=np.float64).copy(),
            np.asarray(self._snap["ee_quat_wxyz"], dtype=np.float64).copy(),
        )

    def ee_jacobian(self) -> np.ndarray:
        return np.asarray(self._snap["J"], dtype=np.float64).copy()

    def mass_matrix(self) -> np.ndarray:
        return np.asarray(self._snap["M"], dtype=np.float64).copy()

    def gravity_coriolis(self) -> np.ndarray:
        return np.asarray(self._snap["bias"], dtype=np.float64).copy()

    @property
    def torque_limits_nm(self) -> np.ndarray:
        return self._torque_limits_nm

    def measured_wrench_world(self) -> tuple[np.ndarray, np.ndarray]:
        if "filtered_wrench_f" in self._snap and "filtered_wrench_t" in self._snap:
            return (
                np.asarray(self._snap["filtered_wrench_f"], dtype=np.float64).copy(),
                np.asarray(self._snap["filtered_wrench_t"], dtype=np.float64).copy(),
            )
        return (
            np.asarray(self._snap["wrench_f"], dtype=np.float64).copy(),
            np.asarray(self._snap["wrench_t"], dtype=np.float64).copy(),
        )

    def raw_wrench_world(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self._snap["wrench_f"], dtype=np.float64).copy(),
            np.asarray(self._snap["wrench_t"], dtype=np.float64).copy(),
        )

    def step_torque(
        self,
        cmd_torque: np.ndarray,
        *,
        gripper_width_m: float | None = None,
    ) -> dict[str, Any]:
        cmd_list = np.asarray(cmd_torque, dtype=np.float64).reshape(7).tolist()
        rpc_req: dict[str, Any] = {"op": "step_torque", "cmd_torque": cmd_list}
        if gripper_width_m is not None:
            rpc_req["gripper_width_m"] = float(gripper_width_m)
        try:
            res = self._rpc(rpc_req)
        except Exception as exc:
            if not getattr(self, "_checker_error", None):
                self._checker_error = f"step_rpc_error:{type(exc).__name__}: {exc}"
            self._snap["task_success"] = False
            raise
        self._update_from_snap(res["snap"])
        step_out = dict(res["step_out"])
        for vec_key in (
            "q",
            "dq",
            "ee_pos",
            "ee_quat_wxyz",
            "ee_vel",
            "cmd_torque",
            "applied_torque",
            "qfrc_actuator",
            "actuator_force",
            "wrench_world",
        ):
            if vec_key in step_out and not isinstance(step_out[vec_key], np.ndarray):
                step_out[vec_key] = np.asarray(step_out[vec_key], dtype=np.float64)
        return step_out

    def read_state(self) -> dict[str, Any]:
        q = self.data.qpos
        dq = self.data.qvel
        ee_pos, _, ee_quat = self.ee_pose()
        ee_vel = self.ee_jacobian() @ dq
        f_w, t_w = self.measured_wrench_world()
        act_force = np.asarray(self._snap["actuator_force"], dtype=np.float64)
        sat_ratio = float(np.max(np.abs(act_force) / self._torque_limits_nm))
        state: dict[str, Any] = {
            "step": self.control_step,
            "sim_time_s": round(self.sim_time_s, 4),
            "q": np.round(q, 5).tolist(),
            "dq": np.round(dq, 5).tolist(),
            "ee_pos_m": np.round(ee_pos, 5).tolist(),
            "ee_quat_wxyz": np.round(ee_quat, 5).tolist(),
            "ee_vel_m_rad_s": np.round(ee_vel, 5).tolist(),
            "actuator_force_nm": np.round(act_force, 4).tolist(),
            "wrench_world_n_nm": np.round(np.concatenate([f_w, t_w]), 4).tolist(),
            "force_norm_n": round(float(np.linalg.norm(f_w)), 4),
            "torque_saturation_ratio": round(sat_ratio, 4),
        }
        if self.has_gripper:
            state["gripper_width_m"] = round(self.gripper_width_m(), 5)
            state["gripper_target_width_m"] = round(self._gripper_target_width_m, 5)
            if "gripper_pad_offset_m" in self._snap:
                state["gripper_pad_offset_m"] = round(float(self._snap["gripper_pad_offset_m"]), 5)
        return state

    def base_to_world(self) -> np.ndarray:
        return self._base_to_world.copy()

    def camera_calibration(self, camera_name: str) -> dict[str, Any]:
        return dict(self._camera_cals[camera_name])

    def render_cameras(
        self, camera_names: tuple[str, ...] | list[str] | None = None,
        *, resolution: tuple[int, int] | None = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        names = tuple(camera_names) if camera_names is not None else self.camera_names
        resolution = _validate_render_resolution(resolution)
        req = {"op": "render_cameras", "names": names}
        if resolution is not None:
            req["resolution"] = resolution
        res = self._rpc(req)
        _update_capture_calibrations(self, res["cals"])
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, payload in res["frames"].items():
            if isinstance(payload, tuple):
                out[name] = payload
            else:
                rgb = np.frombuffer(payload["rgb_bytes"], dtype=np.uint8).reshape(
                    tuple(payload["rgb_shape"])
                ).copy()
                depth = np.frombuffer(payload["depth_bytes"], dtype=np.float32).reshape(
                    tuple(payload["depth_shape"])
                ).copy()
                out[name] = (rgb, depth)
        return out

    def unproject_pixel(
        self,
        *,
        camera_name: str,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        u: float,
        v: float,
        normalized: bool = False,
        patch_radius_px: int = 1,
        label: str | None = None,
    ) -> dict[str, Any]:
        return unproject_calibrated_pixel(
            camera_name=camera_name,
            calibration=self.camera_calibration(camera_name),
            rgb=rgb,
            depth_m=depth_m,
            u=u,
            v=v,
            normalized=normalized,
            patch_radius_px=patch_radius_px,
            label=label,
        )

    def _extra_robot_spec_fields(self) -> dict[str, Any]:
        return {}

    def export_robot_workspace(self, workspace_dir: Path) -> dict[str, str]:
        """Export robot-only MJCF and honest static robot_spec.json (ZERO scene leaks, ZERO .npy files)."""
        from ._mujoco_support import export_mujoco_panda_workspace
        from .controllers import panda_gripper_spec

        return export_mujoco_panda_workspace(
            self,
            workspace_dir,
            mjcf_filename=self.robot_xml_filename,
            robot=self.robot_name,
            ee_site=self._ee_site_name,
            ft_site=self._ft_site_name,
            has_ft_sensor=bool(self.has_ft_sensor),
            include_benchmark_fields=True,
            extra_spec={
                **panda_gripper_spec(
                    self.ee_pose()[2] if getattr(self, "_snap", None) else None,
                    PANDA_HAND_TO_GRIP_SITE_TRANSFORM,
                    (self._gripper_min_width_m, self._gripper_max_width_m),
                    include_pad_geometry=False,
                    base_to_world=self._base_to_world,
                ),
                **self._extra_robot_spec_fields(),
            },
        )
