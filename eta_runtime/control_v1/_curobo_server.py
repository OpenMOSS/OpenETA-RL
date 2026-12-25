"""Host-only shared cuRobo RPC daemon, episode Unix proxy, and process spawner.

Excluded from ``<desk>/robot_sdk/`` via ``ROBOT_SDK_DENYLIST`` (``HOST_SANDBOX_OR_DAEMON``).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import logging
import os
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
from collections import OrderedDict
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from . import curobo_bridge as _cb
from ._curobo_local import (
    _CUDA_PLANNER_LOCK,
    _LocalCuroboBackend,
    _disable_curobo_runtime_cuda_graphs,
    _filter_exempt_obstacles_base,
    _guard_and_sanitize_planner_result,
    _is_cuboid_cache_full_error,
    _is_cuda_graph_or_stream_error,
)
from ._curobo_model import (
    _record_curobo_error,
    resolve_relative_urdf_in_yml_text,
)

logger = logging.getLogger(__name__)

DEFAULT_CUROBO_RPC_SOCKET = "/tmp/eta_curobo.sock"
DEFAULT_CUROBO_RPC_LOCK = "/tmp/eta_curobo.sock.lock"
DEFAULT_RPC_POOL_MAX_ENTRIES = 8


class _CuroboRpcDispatcher:
    """Thread-safe LRU pool caching planner instances by robot YAML, tool frame and API mode."""

    def __init__(
        self,
        planner_factory: Any = None,
        *,
        backend_label: str | None = None,
        max_entries: int = DEFAULT_RPC_POOL_MAX_ENTRIES,
        urdf_cache_dir: Path | str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._pool: OrderedDict[tuple[str, str, bool], Any] = OrderedDict()
        self._tmp_files_by_key: dict[tuple[str, str, bool], Path] = {}
        self._tmp_files: list[Path] = []
        self._factory = planner_factory
        self._backend_label = backend_label
        self._max_entries = max(1, int(max_entries))
        self._urdf_cache_dir = Path(urdf_cache_dir) if urdf_cache_dir is not None else None

    @staticmethod
    def _destroy_planner(planner: Any) -> None:
        if hasattr(planner, "destroy"):
            try:
                planner.destroy()
            except Exception:
                logger.warning("Failed to destroy evicted cuRobo planner", exc_info=True)

    def _evict_key_locked(self, key: tuple[str, str, bool]) -> None:
        evicted_planner = self._pool.pop(key, None)
        if evicted_planner is not None:
            self._destroy_planner(evicted_planner)
        self._remove_tmp_yml_locked(key)

    def _remove_tmp_yml_locked(self, key: tuple[str, str, bool]) -> None:
        old_tmp = self._tmp_files_by_key.pop(key, None)
        if old_tmp is not None:
            old_tmp.unlink(missing_ok=True)
            with contextlib.suppress(ValueError):
                self._tmp_files.remove(old_tmp)

    def _evict_if_needed_locked(self) -> None:
        while len(self._pool) >= self._max_entries:
            self._evict_key_locked(next(iter(self._pool)))

    def _resolve_planner_key(
        self, req: dict[str, Any], *, lib_mode: bool = False,
    ) -> tuple[tuple[str, str, bool], str | None, str | None]:
        raw_tf = req.get("tool_frame")
        tool_frame = str(raw_tf) if raw_tf else ("" if lib_mode else "grip_site")
        yml_content = req.get("robot_yml_content")
        yml_path = req.get("robot_yml_path")
        if not yml_content and yml_path and Path(str(yml_path)).is_file():
            yp = Path(str(yml_path)).resolve()
            yml_content = resolve_relative_urdf_in_yml_text(yp.read_text(encoding="utf-8"), yp.parent)
        elif yml_content and yml_path:
            yp = Path(str(yml_path)).resolve()
            yml_content = resolve_relative_urdf_in_yml_text(str(yml_content), yp.parent)

        sha = str(req.get("yml_sha256") or "")
        canonical_content: str | None = None
        if yml_content:
            canonical_content, canon_sha = _cb._canonicalize_robot_yml_content(
                str(yml_content), cache_dir=self._urdf_cache_dir
            )
            if canon_sha is not None:
                sha = canon_sha
            elif not sha:
                sha = hashlib.sha256(str(yml_content).encode("utf-8")).hexdigest()

        return (sha, tool_frame, lib_mode), canonical_content, str(yml_path) if yml_path else None

    def get_planner(
        self,
        req: dict[str, Any],
        *,
        use_cuda_graph: bool | None = None,
        lib_mode: bool = False,
        _resolved: tuple[tuple[str, str, bool], str | None, str | None] | None = None,
    ) -> Any:
        key, canonical_content, yml_path = _resolved or self._resolve_planner_key(req, lib_mode=lib_mode)
        sha, tool_frame, lib_mode = key
        with self._lock:
            if key in self._pool:
                self._pool.move_to_end(key)
                return self._pool[key]

            self._evict_if_needed_locked()
            if self._factory is not None:
                factory_req = dict(req)
                if canonical_content is not None:
                    factory_req["robot_yml_content"] = canonical_content
                if sha:
                    factory_req["yml_sha256"] = sha
                if use_cuda_graph is not None:
                    factory_req["use_cuda_graph"] = bool(use_cuda_graph)
                planner = self._factory(factory_req)
                self._pool[key] = planner
                return planner

            ver = _cb.detect_curobo_version()
            if ver == "0.7":
                raise RuntimeError(_cb._UNSUPPORTED_CUROBO_V07)
            tmp_p: Path | None = None
            if canonical_content:
                import tempfile

                fd, tmp_name = tempfile.mkstemp(prefix="eta_curobo_rpc_", suffix=".yml")
                os.close(fd)
                tmp_p = Path(tmp_name)
                tmp_p.write_text(canonical_content, encoding="utf-8")
                yml_path = str(tmp_p)
            if not yml_path:
                raise ValueError("Missing robot_yml_content / robot_yml_path in cuRobo RPC request")
            eff_cuda_graph = False if use_cuda_graph is None else bool(use_cuda_graph)
            if not eff_cuda_graph:
                _disable_curobo_runtime_cuda_graphs()
            try:
                if ver == "0.9":
                    options = {"lib_mode": True} if lib_mode else {}
                    planner = _cb.LocalCuroboV09Backend(
                        yml_path, tool_frame=tool_frame or None, use_cuda_graph=eff_cuda_graph, **options,
                    )
                else:
                    raise RuntimeError("No CUDA cuRobo installation available on RPC server.")
            except Exception:
                if tmp_p is not None:
                    tmp_p.unlink(missing_ok=True)
                raise
            self._pool[key] = planner
            if tmp_p is not None:
                self._tmp_files.append(tmp_p)
                self._tmp_files_by_key[key] = tmp_p
            return planner

    def _dispatch_once(self, endpoint: str, req: dict[str, Any], planner: Any) -> dict[str, Any]:
        if endpoint == "/fk":
            p, q = planner.compute_fk(req["q"], arm=req.get("arm"))
            return _cb._sanitize_json_numbers({"pos_base": p.tolist(), "quat_wxyz_base": q.tolist()})
        if endpoint == "/check_self_collision":
            ok, cost = planner.check_self_collision(req["q"], arm=req.get("arm"))
            return _cb._sanitize_json_numbers({"self_collision_free": bool(ok), "self_collision_cost": float(cost)})
        if endpoint not in ("/solve_ik", "/plan_motion"):
            raise ValueError(f"Unknown cuRobo RPC endpoint: {endpoint}")
        ignore_obs = req.get("ignore_obstacles")
        eff_obs, ignored_names = _filter_exempt_obstacles_base(req.get("obstacles_base"), ignore_obs)
        options = {"obstacles_base": eff_obs, "arm": req.get("arm")}
        if isinstance(planner, _LocalCuroboBackend):
            options["retry_transient"] = False  # handle() owns recovery for RPC calls.
        if endpoint == "/solve_ik":
            solve = planner.solve_ik
            solver_args = {
                "target_pos_base": np.asarray(req["target_pos_base"], dtype=np.float64),
                "target_quat_wxyz_base": np.asarray(req["target_quat_wxyz_base"], dtype=np.float64),
                "seed_q": np.asarray(req["seed_q"], dtype=np.float64) if req.get("seed_q") is not None else None,
            }
        else:
            poses = [
                (
                    np.asarray(item["pos_base"], dtype=np.float64),
                    np.asarray(item["quat_wxyz_base"], dtype=np.float64),
                )
                for item in req["target_poses_base"]
            ]
            solve = planner.plan_motion
            solver_args = {
                "target_poses_base": poses,
                "start_q": np.asarray(req["start_q"], dtype=np.float64),
                "max_waypoints": int(req.get("max_waypoints", 48)),
                "max_attempts": int(req.get("max_attempts", 6)),
            }
            if req.get("attached_spheres"):
                solver_args["attached_spheres"] = _cb._validate_attached_spheres(req["attached_spheres"])
        raw = _cb._call_with_optional_ignore_obstacles(solve, {**solver_args, **options}, ignore_obs)
        if ignored_names and not raw.get("ignored_obstacles"):
            raw["ignored_obstacles"] = ignored_names
        return _guard_and_sanitize_planner_result(
            raw,
            op=endpoint[1:],
            default_backend_name=getattr(planner, "backend_name", "curobo"),
            default_tool_frame=str(req.get("tool_frame") or getattr(planner, "tool_frame", "grip_site")),
        )

    def handle(self, endpoint: str, req: dict[str, Any] | None) -> dict[str, Any]:
        if endpoint in ("/health", "/healthz"):
            ver = self._backend_label or _cb.detect_curobo_version() or "custom_stub"
            if ver == "0.7":
                raise RuntimeError(_cb._UNSUPPORTED_CUROBO_V07)
            return {"status": "ok", "backend": ver, "cached_planners": len(self._pool)}
        assert req is not None
        lib_mode = endpoint in _cb._LIB_OPS
        if lib_mode:
            args = _cb._validate_lib_call(endpoint, req, robot_fields=_cb._LIB_ROBOT_FIELDS)
        elif endpoint not in ("/fk", "/check_self_collision", "/solve_ik", "/plan_motion"):
            raise ValueError(f"Unknown cuRobo RPC endpoint: {endpoint}")

        resolved = self._resolve_planner_key(req, lib_mode=lib_mode)
        queued = time.monotonic()
        with _CUDA_PLANNER_LOCK:
            acquired = time.monotonic()
            use_cuda_graph_override: bool | None = None
            for attempt in range(2):
                try:
                    try:
                        planner = self.get_planner(req, use_cuda_graph=use_cuda_graph_override, _resolved=resolved)
                    except ValueError as exc:
                        raise RuntimeError(f"cuRobo planner setup failed: {exc}") from exc
                    if lib_mode:
                        solving = time.monotonic()
                        result = getattr(planner, _cb._LIB_OPS[endpoint][0])(**args)
                        return dict(result, metadata={"queue_wait_s": acquired - queued, "solve_s": time.monotonic() - solving})
                    return self._dispatch_once(endpoint, req, planner)
                except Exception as exc:
                    is_graph_err = _is_cuda_graph_or_stream_error(exc)
                    is_cache_err = _is_cuboid_cache_full_error(exc)
                    if (lib_mode or endpoint in ("/solve_ik", "/plan_motion")) and (is_graph_err or is_cache_err):
                        with self._lock:
                            self._evict_key_locked(resolved[0])
                        if is_graph_err:
                            _disable_curobo_runtime_cuda_graphs()
                        _cb._reset_cuda_stream_state()
                        if is_graph_err:
                            use_cuda_graph_override = False
                        if attempt == 0:
                            logger.warning(
                                "cuRobo RPC %s hit %s (%s); evicting planner, rebuilding, and retrying once",
                                endpoint,
                                "CUDA graph poisoning" if is_graph_err else "cuboid cache saturation",
                                exc,
                            )
                            continue
                    raise

    def close(self) -> None:
        with _CUDA_PLANNER_LOCK, self._lock:
            for p in self._pool.values():
                self._destroy_planner(p)
            self._pool.clear()
            for f in self._tmp_files:
                f.unlink(missing_ok=True)
            self._tmp_files.clear()
            self._tmp_files_by_key.clear()


class _UnixThreadingServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    request_queue_size = 64


def _bind_private_rpc_socket(
    path: Path, handler: type[BaseHTTPRequestHandler], *, uid: int | None = None,
) -> _UnixThreadingServer:
    server = _UnixThreadingServer(str(path), handler, bind_and_activate=False)
    bound = False
    try:
        server.server_bind()
        bound = True
        path.chmod(0o600)
        if uid is not None:
            os.chown(path, uid, uid)
        server.server_activate()
    except BaseException:
        server.server_close()
        if bound:
            path.unlink(missing_ok=True)
        raise
    return server


def _rpc_handler(
    dispatch: Callable, expected_token: str | None = None, *, episode: bool = False,
) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            if episode:
                self.request.settimeout(10)
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj if episode else _cb._sanitize_json_numbers(obj), allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not expected_token:
                return True
            if self.headers.get("Authorization") != f"Bearer {expected_token}":
                self._send_json(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if episode:
                self._send_json(405, {"error": "episode cuRobo only accepts POST /lib requests"})
                return
            try:
                out = dispatch(self.path, None)
                self._send_json(200, out)
            except Exception as exc:
                _record_curobo_error("rpc_server_handler_error", f"cuRobo RPC GET {self.path} failed", exc)
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_POST(self) -> None:
            bounded = episode or self.path.startswith("/lib/")
            if bounded:
                self.close_connection = True
            if not self._check_auth():
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if bounded and not 0 < n <= _cb._LIB_BODY_LIMIT:
                    self._send_json(413, {"error": "cuRobo request exceeds the permitted payload size"})
                    return
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                out = dispatch(self.path, body)
            except Exception as exc:
                if bounded and isinstance(exc, (ValueError, RecursionError)):
                    self._send_json(400, {"error": str(exc)})
                    return
                _record_curobo_error("rpc_server_handler_error", f"cuRobo RPC POST {self.path} failed", exc)
                if episode:
                    cause = exc.__cause__ or exc
                    exc_text = f"{exc}\n{cause}"
                    if isinstance(cause, urllib.error.HTTPError):
                        try:
                            exc_text += "\n" + cause.read().decode("utf-8", errors="replace")
                        except Exception:
                            pass
                    if "cudaErrorInsufficientDriver" in exc_text:
                        error = "cuRobo host CUDA driver incompatible (cudaErrorInsufficientDriver)"
                    elif "CUDA error" in exc_text or "CUDA unavailable" in exc_text:
                        error = "cuRobo host CUDA backend error"
                    else:
                        error = "cuRobo host request failed"
                else:
                    error = f"{type(exc).__name__}: {exc}"
                self._send_json(502 if episode else 500, {"error": error})
            else:
                self._send_json(200, out)

    return _Handler


class EpisodeCuroboProxyServer:
    """Bind episode-visible robot names to trusted YAML snapshots for shared host RPC."""

    def __init__(
        self,
        short_tmp_dir: Path,
        uid: int | None,
        robot_ymls: Mapping[str, Path | str],
        *,
        rpc_url: str,
        token: str | None = None,
        event_logger: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.socket_path = Path(short_tmp_dir).absolute() / "curobo.sock"
        if len(os.fsencode(self.socket_path)) > 107:
            raise ValueError("episode cuRobo socket path exceeds 107 bytes")
        if not robot_ymls or not all(map(_cb._lib_name, robot_ymls)):
            raise ValueError("expected at least one authorized robot name")
        self._robots: dict[str, str] = {}
        for name, path in robot_ymls.items():
            yp = Path(path).resolve()
            self._robots[name] = resolve_relative_urdf_in_yml_text(yp.read_text(encoding="utf-8"), yp.parent)
        self._uid = uid
        self._rpc_url = rpc_url
        self._token = token if token is not None else os.environ.get("ETA_CUROBO_RPC_TOKEN")
        self._event_logger = event_logger
        self._server: _UnixThreadingServer | None = None

    def _forward(self, endpoint: str, body: Any) -> dict[str, Any]:
        payload = _cb._validate_lib_call(endpoint, body, robot_fields={"robot"})
        robot = body.get("robot")
        if isinstance(robot, str) and robot.startswith("./"):
            robot = robot[2:]
        if not isinstance(robot, str) or robot not in self._robots:
            raise ValueError("robot YAML is not authorized for this episode")
        payload["robot_yml_content"] = self._robots[robot]
        started = time.monotonic()
        event = {"event": "curobo_lib_rpc", "endpoint": endpoint, "robot": robot}
        try:
            result = _cb._rpc_request(
                self._rpc_url,
                "POST",
                endpoint,
                payload,
                token=self._token,
                timeout_s=180.0,
                max_retries=0,
            )
            event.update(result.get("metadata", {}))
            event["status"] = "ok"
            return result
        except _cb._RpcClientError as exc:
            event["status"] = "error"
            if _cb._HOST_PATH_RE.search(str(exc)):
                raise RuntimeError("host cuRobo call failed") from exc
            event["error"] = str(exc)
            raise
        except Exception as exc:
            event["status"] = "error"
            raise RuntimeError("host cuRobo call failed") from exc
        finally:
            if self._event_logger is not None:
                event["wall_s"] = time.monotonic() - started
                try:
                    self._event_logger(event)
                except Exception:
                    logger.warning("cuRobo episode event logger failed", exc_info=True)

    def start(self) -> Path:
        if self._server is not None:
            return self.socket_path
        server = _bind_private_rpc_socket(
            self.socket_path, _rpc_handler(self._forward, episode=True), uid=self._uid,
        )
        server.daemon_threads = False
        try:
            threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        except BaseException:
            server.server_close()
            self.socket_path.unlink(missing_ok=True)
            raise
        self._server = server
        return self.socket_path

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
            self.socket_path.unlink(missing_ok=True)

    def __enter__(self) -> "EpisodeCuroboProxyServer":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()


class CuroboRpcServer:
    """Shared host/node HTTP or AF_UNIX RPC server hosting one bounded CUDA cuRobo pool."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        unix_socket: str | None = None,
        token: str | None = None,
        planner_factory: Any = None,
        backend_label: str | None = None,
        max_entries: int = DEFAULT_RPC_POOL_MAX_ENTRIES,
        urdf_cache_dir: Path | str | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.unix_socket = unix_socket
        self.token = token
        self.dispatcher = _CuroboRpcDispatcher(
            planner_factory,
            backend_label=backend_label,
            max_entries=max_entries,
            urdf_cache_dir=urdf_cache_dir,
        )
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self.unix_socket:
            return f"unix://{self.unix_socket}"
        if self._server is not None:
            _, actual_port = self._server.server_address
            return f"http://{self.host}:{actual_port}"
        return f"http://{self.host}:{self.port}"

    def start(self) -> str:
        handler = _rpc_handler(self.dispatcher.handle, self.token)
        if self.unix_socket:
            sock_p = Path(self.unix_socket)
            pid_p = _curobo_pid_path(str(sock_p))
            owner_pid = _read_daemon_pid(pid_p)
            if owner_pid is not None and owner_pid != os.getpid() and _is_daemon_pid_alive(owner_pid):
                raise RuntimeError(
                    f"Refusing to clobber active cuRobo RPC socket {sock_p} owned by live pid={owner_pid}"
                )
            sock_p.unlink(missing_ok=True)
            sock_p.parent.mkdir(parents=True, exist_ok=True)
            self._server = _bind_private_rpc_socket(sock_p, handler)
            _write_daemon_pid(pid_p, os.getpid())
        else:
            self._server = ThreadingHTTPServer((self.host, self.port), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self.unix_socket:
            Path(self.unix_socket).unlink(missing_ok=True)
            pid_p = _curobo_pid_path(str(self.unix_socket))
            if _read_daemon_pid(pid_p) == os.getpid():
                pid_p.unlink(missing_ok=True)
        self.dispatcher.close()

    def __enter__(self) -> "CuroboRpcServer":
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()


def _resolve_curobo_rpc_python(python_executable: str | None = None) -> str:
    """Pick the Python interpreter used to spawn the shared per-node cuRobo RPC daemon."""
    if python_executable:
        return str(python_executable)
    env_py = os.environ.get("ETA_CUROBO_RPC_PYTHON")
    if env_py:
        return env_py
    candidates: list[str] = []
    eta_ctrl_py = os.environ.get("ETA_CONTROL_PYTHON")
    if eta_ctrl_py:
        candidates.append(eta_ctrl_py)
    repo_venv = Path(__file__).resolve().parents[2] / ".venv-curobo" / "bin" / "python"
    if repo_venv.is_file():
        candidates.append(str(repo_venv))
    candidates.append(sys.executable)
    seen: set[str] = set()
    probe_code = "import torch; from curobo.motion_planner import MotionPlanner; assert torch.cuda.is_available()"
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if not Path(cand).is_file():
            continue
        try:
            res = subprocess.run(
                [cand, "-c", probe_code],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if res.returncode == 0:
                return cand
        except Exception as exc:
            _record_curobo_error("rpc_python_probe_error", f"Failed probing cuRobo Python candidate {cand}", exc)
            continue
    if repo_venv.is_file():
        return str(repo_venv)
    return sys.executable


def _curobo_pid_path(sock_str: str) -> Path:
    return Path(f"{sock_str}.pid")


def _read_daemon_pid(pid_path: Path) -> int | None:
    try:
        raw = pid_path.read_text(encoding="utf-8").strip()
        return int(raw) if raw else None
    except (OSError, ValueError):
        return None


def _write_daemon_pid(pid_path: Path, pid: int) -> None:
    try:
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = pid_path.with_name(f".{pid_path.name}.{os.getpid()}.tmp")
        tmp.write_text(f"{int(pid)}\n", encoding="utf-8")
        os.replace(tmp, pid_path)
    except OSError:
        pass


def _is_daemon_pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            stat_txt = stat_path.read_text(encoding="utf-8", errors="replace")
            after_comm = stat_txt.rsplit(")", 1)[-1].split()
            if after_comm and after_comm[0] in ("Z", "X", "x"):
                return False
        except OSError:
            pass
    return True


def _kill_and_reap_proc(proc: Any) -> None:
    """Terminate and reap our own spawned cuRobo daemon Popen handle."""
    pid = getattr(proc, "pid", None)
    if pid is None or int(pid) <= 0 or int(pid) == os.getpid():
        return
    if os.name == "posix" and hasattr(os, "killpg"):
        try:
            os.killpg(int(pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if hasattr(proc, "kill"):
        try:
            proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if hasattr(proc, "wait"):
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _daemon_log_tail(log_path: Path) -> str:
    with contextlib.suppress(OSError):
        return log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
    return ""


def ensure_local_curobo_rpc_server(
    socket_path: str = DEFAULT_CUROBO_RPC_SOCKET,
    *,
    lock_path: str | None = None,
    python_executable: str | None = None,
    cuda_visible_devices: str = "0",
    startup_timeout_s: float = 60.0,
    health_timeout_s: float = 10.0,
    health_retries: int = 2,
    token: str | None = None,
) -> str:
    """Ensure ONE detached per-node shared cuRobo RPC daemon is listening on ``socket_path``."""
    sock_str = str(socket_path)
    if len(sock_str.encode("utf-8")) >= 107:
        raise ValueError(f"AF_UNIX socket_path must be < 107 bytes, got {len(sock_str.encode('utf-8'))}: {sock_str!r}")
    rpc_url = f"unix://{sock_str}"
    resolved_token = token if token is not None else os.environ.get("ETA_CUROBO_RPC_TOKEN")
    pid_path = _curobo_pid_path(sock_str)
    eff_health_timeout_s = max(10.0, float(health_timeout_s))
    eff_health_retries = max(0, int(health_retries))

    last_health_exc: list[BaseException | None] = [None]

    def _is_healthy(*, retries: int = eff_health_retries, per_try_timeout_s: float = eff_health_timeout_s) -> bool:
        if not os.path.exists(sock_str):
            last_health_exc[0] = FileNotFoundError(sock_str)
            return False
        attempts = 1 + max(0, int(retries))
        for attempt in range(attempts):
            meta: dict[str, Any] = {}
            try:
                res = _cb._rpc_request(
                    rpc_url,
                    "GET",
                    "/healthz",
                    token=resolved_token,
                    timeout_s=per_try_timeout_s,
                    max_retries=0,
                    out_meta=meta,
                )
                if res.get("status") == "ok":
                    peer_pid = meta.get("peer_pid")
                    if isinstance(peer_pid, int) and peer_pid > 0 and _read_daemon_pid(pid_path) != peer_pid:
                        _write_daemon_pid(pid_path, peer_pid)
                    last_health_exc[0] = None
                    return True
                last_health_exc[0] = RuntimeError(f"Unhealthy /healthz response: {res!r}")
            except Exception as exc:
                last_health_exc[0] = exc
                _record_curobo_error(
                    "rpc_health_probe_error",
                    f"cuRobo RPC /healthz probe failed at {rpc_url}",
                    exc,
                    level=logging.DEBUG,
                )
            if attempt + 1 < attempts:
                if not os.path.exists(sock_str):
                    last_health_exc[0] = FileNotFoundError(sock_str)
                    return False
                time.sleep(0.25 * (attempt + 1))
        return False

    if _is_healthy():
        return rpc_url

    resolved_lock = (
        str(lock_path)
        if lock_path is not None
        else (DEFAULT_CUROBO_RPC_LOCK if sock_str == DEFAULT_CUROBO_RPC_SOCKET else f"{sock_str}.lock")
    )
    Path(resolved_lock).parent.mkdir(parents=True, exist_ok=True)
    with open(resolved_lock, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if _is_healthy():
                return rpc_url

            # NEVER unlink an existing socket while the recorded daemon PID is still alive!
            recorded_pid = _read_daemon_pid(pid_path)
            if _is_daemon_pid_alive(recorded_pid):
                wait_deadline = time.monotonic() + max(float(startup_timeout_s), eff_health_timeout_s)
                while time.monotonic() < wait_deadline and _is_daemon_pid_alive(recorded_pid):
                    if _is_healthy(retries=0, per_try_timeout_s=eff_health_timeout_s):
                        return rpc_url
                    time.sleep(0.25)
                if _is_daemon_pid_alive(recorded_pid):
                    if isinstance(last_health_exc[0], _cb._RESPAWN_RPC_EXC_TYPES):
                        if not os.path.exists(sock_str):
                            try:
                                pid_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        raise RuntimeError(
                            f"Live cuRobo RPC daemon (pid={recorded_pid}) at {rpc_url!r} refused /healthz "
                            f"for {startup_timeout_s:.1f}s ({type(last_health_exc[0]).__name__}: {last_health_exc[0]})"
                        )
                    return rpc_url

            # Only unlink stale socket & PID file when daemon PID is confirmed dead AND /healthz failed.
            try:
                Path(sock_str).unlink(missing_ok=True)
                pid_path.unlink(missing_ok=True)
            except OSError:
                pass
            Path(sock_str).parent.mkdir(parents=True, exist_ok=True)

            resolve_py = vars(_cb).get("_resolve_curobo_rpc_python") or _resolve_curobo_rpc_python
            py_exe = resolve_py(python_executable)
            log_path = Path(f"{sock_str}.log")
            cmd = [
                py_exe,
                "-m",
                "eta_runtime.control_v1.curobo_bridge",
                "--rpc-server",
                "--unix-socket",
                sock_str,
            ]
            if resolved_token:
                cmd.extend(["--token", resolved_token])

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = os.environ.get("ETA_CUROBO_RPC_CUDA_VISIBLE_DEVICES", cuda_visible_devices)
            repo_root = str(Path(__file__).resolve().parents[2])
            cur_pp = env.get("PYTHONPATH", "")
            if repo_root not in cur_pp.split(os.pathsep):
                env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{cur_pp}" if cur_pp else repo_root

            with open(log_path, "ab") as log_fh:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )
            _write_daemon_pid(pid_path, proc.pid)

            deadline = time.monotonic() + float(startup_timeout_s)
            while time.monotonic() < deadline:
                if _is_healthy(retries=0, per_try_timeout_s=min(eff_health_timeout_s, max(2.0, deadline - time.monotonic()))):
                    return rpc_url
                rc = proc.poll()
                if rc is not None:
                    pid_path.unlink(missing_ok=True)
                    Path(sock_str).unlink(missing_ok=True)
                    tail = _daemon_log_tail(log_path)
                    raise RuntimeError(
                        f"Auto-started cuRobo RPC server exited early (rc={rc}, cmd={cmd!r}, log={tail!r})"
                    )
                time.sleep(0.1)

            _kill_and_reap_proc(proc)
            try:
                pid_path.unlink(missing_ok=True)
                Path(sock_str).unlink(missing_ok=True)
            except OSError:
                pass
            tail = _daemon_log_tail(log_path)
            raise RuntimeError(
                f"Timed out after {startup_timeout_s:.1f}s waiting for cuRobo RPC server at {rpc_url!r} (log={tail!r})"
            )
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _main() -> None:
    parser = argparse.ArgumentParser(description="ETA Control v1 Shared cuRobo RPC Server")
    parser.add_argument("--rpc-server", action="store_true", help="Run shared cuRobo RPC daemon.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--unix-socket", default=None, help="Optional AF_UNIX socket path (<107 chars).")
    parser.add_argument("--token", default=os.environ.get("ETA_CUROBO_RPC_TOKEN"))
    parser.add_argument(
        "--max-entries",
        type=int,
        default=int(os.environ.get("ETA_CUROBO_RPC_MAX_ENTRIES", str(DEFAULT_RPC_POOL_MAX_ENTRIES))),
        help="Maximum LRU cached planner entries before evicting and calling .destroy().",
    )
    args = parser.parse_args()

    if not args.rpc_server:
        parser.print_help()
        return

    ver = _cb.detect_curobo_version()
    if ver == "0.7":
        raise RuntimeError(_cb._UNSUPPORTED_CUROBO_V07)
    if ver is None:
        raise SystemExit("ERROR: CUDA + cuRobo is required to run the cuRobo RPC server.")

    srv = CuroboRpcServer(
        host=args.host,
        port=args.port,
        unix_socket=args.unix_socket,
        token=args.token,
        max_entries=args.max_entries,
    )
    stop_event = threading.Event()

    def _handle_stop_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_stop_sig)
    signal.signal(signal.SIGINT, _handle_stop_sig)
    url = srv.start()
    print(f"ETA cuRobo RPC server ({ver}) listening on {url}", flush=True)
    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=1.0)
    finally:
        srv.stop()


if __name__ == "__main__":
    _main()
