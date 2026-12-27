"""Parent-side handle for off-process model-authored torque controllers."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_PATH = Path(__file__).resolve().with_name("worker.py")
WORKER_MODULE = "eta_runtime.control_v1.worker"

STARTUP_TIMEOUT_S = 15.0
STEP_TIMEOUT_S = 0.5  # 500 ms wall cap per 100 Hz control step (catches infinite loops cleanly)
RLIMIT_CPU_S = 1800
RLIMIT_AS_BYTES = 4 * 1024**3
RLIMIT_FSIZE_BYTES = 8 * 1024**2

_SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
}


def _disk_tmp_root() -> str | None:
    """Prefer NVMe ``/jobutils/eta-tmp`` (fallback ``/var/tmp``) over RAM-backed ``/tmp`` tmpfs."""
    jobutils = Path("/jobutils")
    if jobutils.is_dir() and os.access(jobutils, os.W_OK | os.X_OK):
        cand = jobutils / "eta-tmp"
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if os.geteuid() == 0:
                os.chmod(cand, 0o1777)
            return str(cand)
        except OSError:
            pass
    var_tmp = Path("/var/tmp")
    if var_tmp.is_dir() and os.access(var_tmp, os.W_OK | os.X_OK):
        return str(var_tmp)
    return None

_WORKER_ENV_ALLOWLIST = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "MUJOCO_GL",
    "PYOPENGL_PLATFORM",
    "EGL_PLATFORM",
    "LD_LIBRARY_PATH",
    "VIRTUAL_ENV",
)


def _build_worker_pythonpath() -> str | None:
    """Build sanitized third-party ``PYTHONPATH`` excluding repo/framework roots."""
    blocked_roots = {
        str(Path(p).resolve())
        for p in (
            REPO_ROOT,
            os.environ.get("CODE"),
            os.environ.get("VERL"),
            os.environ.get("UNI_AGENT"),
            Path(__file__).resolve().parents[1],
        )
        if p
    }

    def _is_blocked(path_str: str) -> bool:
        try:
            res = str(Path(path_str).resolve())
        except OSError:
            return True
        if res in blocked_roots or any(res.startswith(b + os.sep) for b in blocked_roots):
            return True
        res_p = Path(res)
        return any(
            (res_p / pkg).is_dir() or (res_p / f"{pkg}.py").is_file()
            for pkg in ("eta_runtime", "eta_rl", "verl", "uni_agent")
        )

    kept: list[str] = []
    seen_res: set[str] = set()
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if not entry or _is_blocked(entry):
            continue
        res = str(Path(entry).resolve())
        if res not in seen_res:
            seen_res.add(res)
            kept.append(res)

    try:
        import importlib.util
        import site

        spec = importlib.util.find_spec("mujoco")
        if spec is not None and spec.origin:
            mujoco_parent = Path(spec.origin).resolve().parents[1]
            mj_str = str(mujoco_parent)
            std_roots = {
                str(Path(p).resolve())
                for p in (
                    sys.prefix,
                    sys.base_prefix,
                    *site.getsitepackages(),
                    site.getusersitepackages(),
                )
                if p
            }
            in_std = mj_str in std_roots or any(mj_str.startswith(r + os.sep) for r in std_roots)
            if not in_std and not _is_blocked(mj_str) and mj_str not in seen_res:
                seen_res.add(mj_str)
                kept.append(mj_str)
    except Exception:
        pass

    return os.pathsep.join(kept) if kept else None


class CustomControllerError(Exception):
    """Raised when a custom torque controller fails validation, crashes, or times out."""

    def __init__(self, message: str, kind: str = "model") -> None:
        super().__init__(message)
        self.kind = kind


def _apply_rlimits() -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (RLIMIT_CPU_S, RLIMIT_CPU_S + 10))
    resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS_BYTES, RLIMIT_AS_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (RLIMIT_FSIZE_BYTES, RLIMIT_FSIZE_BYTES))


def _to_wire(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_wire(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_wire(v) for v in obj]
    return obj


@dataclass(frozen=True)
class CustomAction:
    """Normalized action returned by a sandboxed ``compute_action`` / ``compute_torque`` policy."""

    torque: np.ndarray | None = None
    pos: np.ndarray | None = None
    quat_wxyz: np.ndarray | None = None
    q_target: np.ndarray | None = None
    q_left: np.ndarray | None = None
    q_right: np.ndarray | None = None
    left_pos: np.ndarray | None = None
    left_quat_wxyz: np.ndarray | None = None
    right_pos: np.ndarray | None = None
    right_quat_wxyz: np.ndarray | None = None
    gains: dict[str, list[float]] | None = None
    wrench_ff: np.ndarray | None = None
    force_target_n: float | None = None
    gripper: float | str | None = None
    gripper_left: float | str | None = None
    gripper_right: float | str | None = None
    left_arm_drive: dict[str, float | list[float]] | None = None
    right_arm_drive: dict[str, float | list[float]] | None = None
    left_gripper_drive: dict[str, float] | None = None
    right_gripper_drive: dict[str, float] | None = None
    gripper_slew_step: float | None = None
    stop: bool = False
    brake: bool = False
    reason: str | None = None
    info: dict[str, Any] | None = None


def _parse_action_reply(raw: dict[str, Any], *, dof: int, side_dof: int | None) -> CustomAction:
    def _opt_arr(key: str, expected: int) -> np.ndarray | None:
        val = raw.get(key)
        if val is None:
            return None
        arr = np.asarray(val, dtype=np.float64).reshape(expected)
        if not np.all(np.isfinite(arr)):
            raise CustomControllerError(f"controller returned non-finite {key}", kind="model")
        return arr

    def _opt_drive(key: str) -> dict[str, Any] | None:
        val = raw.get(key)
        if val is None:
            return None
        if not isinstance(val, dict):
            raise CustomControllerError(f"controller returned non-dict {key}", kind="model")
        return {
            str(k): ([float(x) for x in v] if isinstance(v, list) else float(v))
            for k, v in val.items()
        }

    eff_side = int(side_dof) if side_dof is not None else dof
    raw_info = raw.get("info")
    info_val = dict(raw_info) if isinstance(raw_info, dict) else None
    raw_slew = raw.get("gripper_slew_step")
    slew_val = float(raw_slew) if raw_slew is not None else None
    if slew_val is not None and not np.isfinite(slew_val):
        raise CustomControllerError("controller returned non-finite gripper_slew_step", kind="model")
    raw_gains = raw.get("gains")
    gains_val: dict[str, list[float]] | None = None
    if isinstance(raw_gains, dict):
        gains_val = {
            str(k): [float(x) for x in v]
            for k, v in raw_gains.items()
            if isinstance(v, list)
        }
    raw_ft = raw.get("force_target_n")
    ft_val = float(raw_ft) if raw_ft is not None else None
    if ft_val is not None and not np.isfinite(ft_val):
        raise CustomControllerError("controller returned non-finite force_target_n", kind="model")
    return CustomAction(
        torque=_opt_arr("torque", dof),
        pos=_opt_arr("pos", 3),
        quat_wxyz=_opt_arr("quat_wxyz", 4),
        q_target=_opt_arr("q_target", dof),
        q_left=_opt_arr("q_left", eff_side),
        q_right=_opt_arr("q_right", eff_side),
        left_pos=_opt_arr("left_pos", 3),
        left_quat_wxyz=_opt_arr("left_quat_wxyz", 4),
        right_pos=_opt_arr("right_pos", 3),
        right_quat_wxyz=_opt_arr("right_quat_wxyz", 4),
        gains=gains_val,
        wrench_ff=_opt_arr("wrench_ff", 6),
        force_target_n=ft_val,
        gripper=raw.get("gripper"),
        gripper_left=raw.get("gripper_left"),
        gripper_right=raw.get("gripper_right"),
        left_arm_drive=_opt_drive("left_arm_drive"),
        right_arm_drive=_opt_drive("right_arm_drive"),
        left_gripper_drive=_opt_drive("left_gripper_drive"),
        right_gripper_drive=_opt_drive("right_gripper_drive"),
        gripper_slew_step=slew_val,
        stop=bool(raw.get("stop", False)),
        brake=bool(raw.get("brake", False)),
        reason=str(raw["reason"]) if raw.get("reason") is not None else None,
        info=info_val,
    )


class SandboxedTorquePolicy:
    """Persistent off-process worker executing model-authored ``compute_action`` / ``compute_torque``."""

    def __init__(
        self,
        code: str,
        *,
        robot_mjcf: str | None = None,
        robot_spec: str | None = None,
        robot_urdf: str | None = None,
        step_timeout_s: float = STEP_TIMEOUT_S,
        uid: int | None = None,
        action_space: str = "torque",
        dof: int = 7,
        dual_arm: bool = False,
        side_dof: int | None = None,
        workspace_dir: Path | str | None = None,
        extra_pythonpath: Sequence[Path | str] = (),
    ) -> None:
        self.code = code
        self.robot_mjcf = robot_mjcf
        self.workspace_dir: Path | None = Path(workspace_dir).resolve() if workspace_dir is not None else None
        if robot_spec is None and self.workspace_dir is not None:
            cand_spec = self.workspace_dir / "robot" / "robot_spec.json"
            if cand_spec.is_file():
                robot_spec = str(cand_spec)
        self.robot_spec = robot_spec
        self.robot_urdf = robot_urdf
        self.step_timeout_s = float(step_timeout_s)
        self.uid = uid
        self.action_space = str(action_space)
        self.dof = int(dof)
        self.dual_arm = bool(dual_arm)
        self.side_dof = int(side_dof) if side_dof is not None else (self.dof // 2 if self.dual_arm else None)
        self.extra_pythonpath: tuple[Path, ...] = tuple(Path(p).resolve() for p in extra_pythonpath)
        self._proc: subprocess.Popen[str] | None = None
        self._scratch: Path | None = None
        self._reader: threading.Thread | None = None
        self._replies: queue.Queue[str] = queue.Queue()
        self._fatal: CustomControllerError | None = None

        self._extra_sys_path: list[str] = []

        self._spawn()
        try:
            reply = self._rpc(
                {
                    "code": code,
                    "workspace_dir": str(self.workspace_dir) if self.workspace_dir is not None else None,
                    "robot_spec": self.robot_spec,
                    "robot_urdf": self.robot_urdf,
                    "robot_mjcf": robot_mjcf,
                    "extra_sys_path": self._extra_sys_path,
                    "action_space": self.action_space,
                    "dof": self.dof,
                    "dual_arm": self.dual_arm,
                    "side_dof": self.side_dof,
                },
                timeout_s=STARTUP_TIMEOUT_S,
                timeout_kind="infra",
            )
        except CustomControllerError:
            self.close()
            raise
        if not reply.get("ok"):
            kind = reply.get("kind") if reply.get("kind") in ("model", "infra") else "model"
            err = str(reply.get("error", "controller failed to load"))
            self.close()
            raise CustomControllerError(err, kind=kind)

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else self._proc.pid

    def _spawn(self) -> None:
        self._scratch = Path(tempfile.mkdtemp(prefix="eta_ctrl_v1_worker_", dir=_disk_tmp_root()))
        from eta_runtime.landlock import (
            build_episode_landlock_rules,
            robot_sdk_pythonpath_entries,
            stage_robot_sdk,
            wrap_isolated_command,
        )

        robot_sdk_dir = stage_robot_sdk()
        env: dict[str, str] = {
            k: os.environ[k]
            for k in _WORKER_ENV_ALLOWLIST
            if k in os.environ and os.environ[k]
        }
        # Prepend workspace helper dirs before robot_sdk_dir in worker sys.path (NOT env PYTHONPATH)
        # so agent-edited copies of control_math.py override the read-only reference while keeping
        # worker os.environ strictly minimal.
        self._extra_sys_path = []
        seen_py: set[str] = set()
        for cand in (
            *self.extra_pythonpath,
            *((self.workspace_dir,) if self.workspace_dir is not None else ()),
            *(Path(p) for p in robot_sdk_pythonpath_entries(robot_sdk_dir)),
        ):
            s = str(cand)
            if s not in seen_py and cand.is_dir():
                seen_py.add(s)
                self._extra_sys_path.append(s)
        worker_pythonpath = _build_worker_pythonpath()
        if worker_pythonpath:
            env["PYTHONPATH"] = worker_pythonpath
        try:
            import site

            if (
                site.ENABLE_USER_SITE
                and site.USER_BASE
                and (self.uid is None or os.geteuid() != 0 or self.uid == os.getuid())
            ):
                ub = str(Path(site.USER_BASE).resolve())
                if ub != str(REPO_ROOT.resolve()) and not str(REPO_ROOT.resolve()).startswith(ub + os.sep):
                    env.setdefault("PYTHONUSERBASE", site.USER_BASE)
        except Exception:
            pass
        env["HOME"] = str(self._scratch)
        env["TMPDIR"] = str(self._scratch)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["NO_PROXY"] = "*"
        env["no_proxy"] = "*"
        env.update(_SINGLE_THREAD_ENV)

        worker_copy = self._scratch / "worker.py"
        shutil.copy2(WORKER_PATH, worker_copy)
        os.chmod(worker_copy, 0o644)

        cmd: list[str]
        if os.geteuid() == 0 and (self.uid is None or int(self.uid) <= 0):
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None
            raise CustomControllerError(
                "sandboxed worker requires unprivileged uid (> 0) when running as root", kind="infra"
            )
        if self.uid is not None and os.geteuid() == 0:
            os.chown(self._scratch, self.uid, self.uid, follow_symlinks=False)
            os.chown(worker_copy, self.uid, self.uid, follow_symlinks=False)
            os.chmod(self._scratch, 0o700)

        try:
            extra_ro: list[Path] = []
            for rp in (self.robot_mjcf, self.robot_urdf, self.robot_spec):
                if rp:
                    p_parent = Path(rp).resolve().parent
                    if p_parent not in extra_ro:
                        extra_ro.append(p_parent)
            if self.workspace_dir is not None and self.workspace_dir.is_dir():
                extra_ro.append(self.workspace_dir)
            ll_rules = build_episode_landlock_rules(
                workspace_dir=self._scratch,
                tmp_dir=self._scratch,
                py_bin=sys.executable,
                robot_sdk_dir=robot_sdk_dir,
                env=env,
                extra_ro=tuple(extra_ro),
            )
            cmd = wrap_isolated_command(
                [sys.executable, str(worker_copy)],
                uid=self.uid if (self.uid is not None and os.geteuid() == 0) else None,
                landlock_rules=ll_rules,
                bootstrap_python=sys.executable,
            )
        except RuntimeError as exc:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None
            raise CustomControllerError(str(exc), kind="infra") from exc

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=self._scratch,
                env=env,
                preexec_fn=_apply_rlimits if os.name == "posix" else None,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            shutil.rmtree(self._scratch, ignore_errors=True)
            self._scratch = None
            raise CustomControllerError(f"failed to start worker: {exc}", kind="infra") from exc
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _pump(self) -> None:
        proc = self._proc
        try:
            assert proc is not None and proc.stdout is not None
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                if line.strip():
                    self._replies.put(line)
        except Exception:
            pass
        self._replies.put("")

    def _fail(self, kind: str, msg: str) -> CustomControllerError:
        self.close()
        self._fatal = CustomControllerError(msg, kind=kind)
        return self._fatal

    def _rpc(self, payload: dict[str, Any], *, timeout_s: float, timeout_kind: str) -> dict[str, Any]:
        if self._fatal is not None:
            raise self._fatal
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise self._fail("infra", "controller worker is closed")
        try:
            proc.stdin.write(json.dumps(_to_wire(payload)) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise self._fail("infra", f"worker pipe error: {exc}") from exc
        try:
            line = self._replies.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise self._fail(
                timeout_kind,
                f"controller step exceeded {timeout_s:g}s wall-time cap",
            ) from exc
        if not line:
            raise self._fail("infra", "controller worker exited unexpectedly")
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise self._fail("infra", f"malformed worker reply: {exc}") from exc
        return data

    def evaluate_action(
        self,
        obs: dict[str, Any],
        goal: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> CustomAction:
        reply = self._rpc(
            {"op": "dry_run" if dry_run else "step", "obs": obs, "goal": goal},
            timeout_s=self.step_timeout_s,
            timeout_kind="model",
        )
        if not reply.get("ok"):
            kind = reply.get("kind") if reply.get("kind") in ("model", "infra") else "model"
            msg = str(reply.get("error", "controller step rejected"))
            if kind == "infra":
                raise self._fail("infra", msg)
            raise CustomControllerError(msg, kind="model")
        raw_action = reply.get("action")
        if not isinstance(raw_action, dict):
            # Backwards-compat with raw torque-only reply shape
            raw_action = {"torque": reply.get("torque"), "stop": False}
        return _parse_action_reply(raw_action, dof=self.dof, side_dof=self.side_dof)

    def evaluate(self, obs: dict[str, Any], goal: dict[str, Any]) -> np.ndarray:
        action = self.evaluate_action(obs, goal)
        if action.torque is None:
            raise CustomControllerError("controller did not return torque vector", kind="model")
        return action.torque

    def close(self) -> None:
        proc, scratch, reader = self._proc, self._scratch, self._reader
        self._proc = self._scratch = self._reader = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    pass
        if reader is not None:
            reader.join(timeout=0.5)
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
