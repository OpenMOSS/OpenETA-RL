"""Public entry points and per-episode isolation for ETA's stock harnesses."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import os
import shutil
import signal
import stat
import time
from collections.abc import Mapping, Sequence
from contextvars import ContextVar, Token
from pathlib import Path
from typing import Any

from eta_rl.contracts.catalog import OPEN_HARNESSES as OPEN_MCP_HARNESSES
from eta_rl.harnesses import _configs, _runners
from eta_rl.harnesses._configs import (
    DEFAULT_COMPACTION_KEEP_RECENT_TOKENS as DEFAULT_COMPACTION_KEEP_RECENT_TOKENS,
    DEFAULT_COMPACTION_RESERVE_TOKENS as DEFAULT_COMPACTION_RESERVE_TOKENS,
    DEFAULT_CONTEXT_WINDOW as DEFAULT_CONTEXT_WINDOW,
    DEFAULT_HTTP_IDLE_TIMEOUT_MS as DEFAULT_HTTP_IDLE_TIMEOUT_MS,
    DEFAULT_MAX_OUTPUT_TOKENS as DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_TURNS as DEFAULT_MAX_TURNS,
    DEFAULT_OPEN_MODEL_NAME as DEFAULT_OPEN_MODEL_NAME,
    MCP_TIMEOUT_S as MCP_TIMEOUT_S,
    PI_CACHED_COMPACTION_CANDIDATES as PI_CACHED_COMPACTION_CANDIDATES,
    PI_VL_SANITIZER_CANDIDATES as PI_VL_SANITIZER_CANDIDATES,
    _deepseek_effective_max_tokens as _deepseek_effective_max_tokens,
    build_codex_config_toml as build_codex_config_toml,
    build_codex_model_catalog_json as build_codex_model_catalog_json,
    build_deepseek_harness_patch_yaml as build_deepseek_harness_patch_yaml,
    build_kimi_agent_md as build_kimi_agent_md,
    build_kimi_config_toml as build_kimi_config_toml,
    build_kimi_mcp_json as build_kimi_mcp_json,
    build_opencode_config_json as build_opencode_config_json,
    build_pi_gateway_models_json as build_pi_gateway_models_json,
    build_pi_mcp_config as build_pi_mcp_config,
    build_pi_mcp_ready_extension_js as build_pi_mcp_ready_extension_js,
    build_pi_settings_json as build_pi_settings_json,
    inspect_kimi_wire_mcp_tools as inspect_kimi_wire_mcp_tools,
    probe_mcp_http_tools as probe_mcp_http_tools,
)
from eta_rl.harnesses._events import (
    EVENT_LOG_FILENAMES,
    detect_gateway_pause_abort as detect_gateway_pause_abort,
    parse_harness_event_stats as parse_harness_event_stats,
)
from eta_rl.isolation.child_env import (
    _safe_is_dir,
    _safe_is_file,
    build_child_env as build_child_env,
    resolve_child_mujoco_gl as resolve_child_mujoco_gl,
    strip_repo_pythonpath as strip_repo_pythonpath,
)


MCP_HARNESSES: tuple[str, ...] = (
    *OPEN_MCP_HARNESSES,
    "claude_code",
)
RUNNER_NAMES: dict[str, str] = {
    "react": "eta_react",
    "claude_code": "eta_claude_code",
    "pi": "eta_pi",
    "codex": "eta_codex",
    "kimi_code": "eta_kimi_code",
    "opencode": "eta_opencode",
    "deepseek_harness": "eta_deepseek_harness",
}


_HARNESS_BINARY_NAMES: dict[str, str] = {
    "pi": "pi",
    "codex": "codex",
    "kimi_code": "kimi",
    "opencode": "opencode",
    "deepseek_harness": "dsh",
    "claude_code": "claude",
}

_STAGED_PATH_DIRS: tuple[Path, ...] = ()


def _staged_path_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = []
    shared_root = os.environ.get("ETA_SHARED_ROOT", "").strip()
    if shared_root:
        for rel in ("open-harnesses/bin", "open-harnesses/node/bin"):
            cand = Path(shared_root) / rel
            if cand not in dirs:
                dirs.append(cand)
    for cand in _STAGED_PATH_DIRS:
        if cand not in dirs:
            dirs.append(cand)
    return tuple(dirs)


_EXTRA_BIN_SEARCH_DIRS = (
    Path.home() / ".kimi-code" / "bin",
    Path.home() / ".bun" / "bin",
    Path.home() / ".local" / "bin",
)


_EPISODE_UID_START = 100_000
_EPISODE_UID_COUNT = 1_000_000
_EPISODE_UID_LOCK_COUNT = 4_096


def episode_uid(desk: Path) -> int:
    digest = hashlib.sha256(str(desk.resolve()).encode()).digest()
    return _EPISODE_UID_START + int.from_bytes(digest[:4], "big") % _EPISODE_UID_COUNT


def reserve_episode_uid(desk: Path, *, lock_dir: Path = Path("/tmp/eta_uid_locks")) -> tuple[int, int]:
    """Return an isolated UID and the locked descriptor that owns its reservation."""
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    dir_stat = lock_dir.lstat()
    if not stat.S_ISDIR(dir_stat.st_mode) or dir_stat.st_uid != os.geteuid() or dir_stat.st_mode & 0o077:
        raise PermissionError(f"Episode UID lock directory must be private and owned by the worker: {lock_dir}")

    base = episode_uid(desk) - _EPISODE_UID_START
    for offset in range(_EPISODE_UID_LOCK_COUNT):
        uid = _EPISODE_UID_START + (base + offset) % _EPISODE_UID_LOCK_COUNT
        fd = os.open(lock_dir / str(uid), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        reserved = False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            # A dead worker's flock disappears, but its processes and private files may survive.
            if os.fstat(fd).st_size:
                _sweep_uid_processes(uid)
                _sweep_uid_tmp_entries(uid)
                os.ftruncate(fd, 0)
            os.write(fd, b"1")
            reserved = True
            return uid, fd
        finally:
            if not reserved:
                os.close(fd)
    raise RuntimeError("No isolated episode UID is available")


def release_episode_uid(fd: int, *, cleaned: bool) -> None:
    """Release the lock and leave a cleanup marker if the UID needs another sweep."""
    try:
        if cleaned:
            os.ftruncate(fd, 0)
    finally:
        # Preserve the inode so competing slots always lock the same file.
        os.close(fd)


def chown_tree(root: Path, uid: int) -> None:
    os.chown(root, uid, uid, follow_symlinks=False)
    for path in root.rglob("*"):
        os.chown(path, uid, uid, follow_symlinks=False)


_SYSTEM_ROOTS = frozenset(Path(p) for p in ("/", "/tmp", "/var", "/var/tmp", "/jobutils"))


def harden_episode_desk_permissions(
    desk: Path,
    *,
    workspace_dir: Path,
    artifact_dir: Path,
    client_cfg_dir: Path,
    uid: int,
) -> None:
    """Enforce ``0o711`` traverse-only root-owned parents and ``0o700`` isolation on episode subdirs."""
    try:
        if (Path("/root").stat().st_mode & 0o777) == 0o700:
            os.chmod("/root", 0o711)
    except OSError:
        pass
    for parent in (desk.parent.parent.parent, desk.parent.parent, desk.parent, desk):
        try:
            if parent in _SYSTEM_ROOTS:
                continue
            parent.chmod(0o711)
        except OSError:
            pass
    artifact_dir.chmod(0o700)
    chown_tree(workspace_dir, uid)
    workspace_dir.chmod(0o700)
    os.chown(client_cfg_dir, uid, uid, follow_symlinks=False)
    client_cfg_dir.chmod(0o700)


def short_tmp_dir(episode_id: str, desk: Path, *, jobutils_root: Path = Path("/jobutils")) -> Path:
    digest = hashlib.sha256(f"{episode_id}:{desk.resolve()}".encode()).hexdigest()[:16]
    if _safe_is_dir(jobutils_root) and os.access(jobutils_root, os.W_OK):
        eta_tmp_root = jobutils_root / "eta-tmp"
        try:
            eta_tmp_root.mkdir(parents=True, exist_ok=True)
            eta_tmp_root.chmod(0o1777)
        except OSError:
            pass
        if _safe_is_dir(eta_tmp_root) and os.access(eta_tmp_root, os.W_OK):
            cand = eta_tmp_root / f"t-{digest}"
            if len(str(cand)) <= 107:
                return cand
    p = Path(f"/tmp/eta-tmp-{digest}")
    assert len(str(p)) <= 107
    return p


def should_archive_full_desk(
    episode_id: str,
    passed: bool,
    sample_rate: float,
    *,
    fail_sample_rate: float | None = None,
) -> bool:
    rate = float(sample_rate if passed else (sample_rate if fail_sample_rate is None else fail_sample_rate))
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    bucket = int(hashlib.sha256(episode_id.encode()).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return bucket < rate


def _archive_desk_ignore(desk: Path):
    ignore = shutil.ignore_patterns(".home", ".tmp", ".uni-agent-shell")

    def ignored(directory: str, names: list[str]) -> set[str]:
        excluded = ignore(directory, names)
        if Path(directory) == desk / "workspace":
            for skip_name in ("obs", "robot_sdk"):
                if skip_name in names:
                    excluded.add(skip_name)
        return excluded

    return ignored


async def archive_episode_desk(
    desk: Path, archive_desk: Path | None, artifact_dir: Path, *, episode_id: str,
    passed: bool, sample_rate: float, fail_sample_rate: float, symlinks: bool = False,
    artifact_names: tuple[str, ...] = ("verdict.json", "episode_meta.json", "submission.json", "mcp_events.jsonl"),
) -> None:
    """Copy a sampled desk or its diagnostic artifacts to the episode archive."""
    if archive_desk is None or archive_desk == desk:
        return
    for path in (archive_desk.parent, archive_desk):
        path.mkdir(parents=True, exist_ok=True)
        try:
            path.chmod(0o700)
        except OSError:
            pass
    if should_archive_full_desk(episode_id, passed, sample_rate, fail_sample_rate=fail_sample_rate):
        await asyncio.to_thread(
            shutil.copytree, desk, archive_desk, symlinks=symlinks, dirs_exist_ok=True,
            ignore=_archive_desk_ignore(desk),
        )
    else:
        art_out = archive_desk / "artifacts"
        art_out.mkdir(parents=True, exist_ok=True)
        for fname in artifact_names:
            src = artifact_dir / fname
            if src.is_file():
                shutil.copy2(src, art_out / fname)


def _pid_is_gone_or_zombie(pid: int) -> bool:
    """Return True when ``pid`` no longer exists or is already a zombie/dead task."""
    stat_path = Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return True
    except OSError:
        return False
    rparen = raw.rfind(")")
    if rparen == -1:
        return False
    rest = raw[rparen + 1 :].lstrip()
    return bool(rest) and rest[0] in ("Z", "X", "x")


def kill_process_group(proc: asyncio.subprocess.Process, *, grace_s: float = 2.0) -> None:
    """Terminate ``proc``'s process group cleanly: ``SIGTERM`` + up to ``grace_s`` wait, then ``SIGKILL``."""
    if proc.returncode is not None:
        return
    pid = proc.pid
    use_pg = True
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        use_pg = False
        try:
            proc.terminate()
        except ProcessLookupError:
            return
        except OSError:
            pass

    if grace_s > 0.0:
        deadline = time.monotonic() + float(grace_s)
        while time.monotonic() < deadline:
            if proc.returncode is not None or _pid_is_gone_or_zombie(pid):
                break
            if use_pg:
                try:
                    os.killpg(pid, 0)
                except ProcessLookupError:
                    return
                except OSError:
                    pass
            time.sleep(0.05)

    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _find_pids_for_uid(uid: int, *, proc_root: Path = Path("/proc")) -> list[int]:
    """Return live PIDs (excluding PID 1 and self) whose ``/proc/<pid>/status`` ``Uid:`` matches ``uid``."""
    my_pid = os.getpid()
    matched: list[int] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return matched
    for entry in entries:
        name = entry.name
        if not name.isdigit():
            continue
        pid = int(name)
        if pid <= 1 or pid == my_pid:
            continue
        try:
            with (entry / "status").open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("Uid:"):
                        parts = line.split()[1:]
                        if any(p.isdigit() and int(p) == uid for p in parts):
                            matched.append(pid)
                        break
        except OSError:
            continue
    return matched


def _sweep_uid_processes(
    uid: int | None,
    *,
    grace_s: float = 1.0,
    proc_root: Path = Path("/proc"),
) -> int:
    """Reap surviving detached grandchildren owned by an isolated per-episode UID.

    Strictly guarded to ``uid >= 100_000`` (matching ``episode_uid()``) and ``os.geteuid() == 0``.
    Sends ``SIGTERM`` first, waits up to ``grace_s``, then sends ``SIGKILL`` to any remaining PIDs.
    """
    if uid is None or int(uid) < 100_000 or os.geteuid() != 0:
        return 0
    target_uid = int(uid)
    pids = _find_pids_for_uid(target_uid, proc_root=proc_root)
    if not pids:
        return 0
    signaled: set[int] = set()
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            signaled.add(pid)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if signaled and grace_s > 0.0:
        deadline = time.monotonic() + float(grace_s)
        while time.monotonic() < deadline:
            remaining = _find_pids_for_uid(target_uid, proc_root=proc_root)
            if not remaining:
                return len(signaled)
            time.sleep(0.05)
    for pid in _find_pids_for_uid(target_uid, proc_root=proc_root):
        try:
            os.kill(pid, signal.SIGKILL)
            signaled.add(pid)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    return len(signaled)


def _sweep_uid_tmp_entries(
    uid: int | None,
    *,
    tmp_root: Path = Path("/tmp"),
) -> int:
    """Remove top-level entries in ``tmp_root`` owned by an isolated per-episode UID.

    Strictly guarded to ``uid >= 100_000`` and ``os.geteuid() == 0``, non-recursive
    without following symlinks, and skips ``eta-uni-*`` tmux socket symlink aliases.
    """
    if uid is None or int(uid) < 100_000 or os.geteuid() != 0:
        return 0
    target_uid = int(uid)
    removed = 0
    try:
        with os.scandir(tmp_root) as it:
            entries = list(it)
    except OSError:
        return 0
    for entry in entries:
        if entry.name.startswith("eta-uni-"):
            continue
        try:
            st = entry.stat(follow_symlinks=False)
        except OSError:
            continue
        if st.st_uid != target_uid:
            continue
        try:
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path, ignore_errors=True)
            else:
                os.unlink(entry.path)
            removed += 1
        except OSError:
            continue
    return removed


def resolve_harness_bin(harness: str, explicit: str | None = None) -> str | None:
    """Resolve CLI binary for ``harness`` via explicit path, env override, PATH, or staged cluster dirs."""
    default_cmd = _HARNESS_BINARY_NAMES.get(harness, harness)
    if explicit and explicit != default_cmd:
        p = Path(explicit)
        if _safe_is_file(p) and os.access(p, os.X_OK):
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found

    if harness in _HARNESS_BINARY_NAMES:
        env_val = os.environ.get(f"ETA_{default_cmd.upper()}_BIN", "").strip()
        if env_val:
            p = Path(env_val)
            if (
                harness == "kimi_code"
                and p.name == default_cmd
                and p.parent.name == "bin"
                and p.parent.parent.name in ("open-harnesses", "open-harnesses-v2", "open-harnesses-v3")
            ):
                staged_v4 = p.parent.parent.parent / "open-harnesses-v4" / "bin" / default_cmd
                if _safe_is_file(staged_v4) and os.access(staged_v4, os.X_OK):
                    return str(staged_v4)
            if _safe_is_file(p) and os.access(p, os.X_OK):
                return str(p)
            found = shutil.which(env_val)
            if found:
                return found
        if harness == "kimi_code":
            shared_root = os.environ.get("ETA_SHARED_ROOT", "").strip()
            if shared_root:
                staged_v4 = Path(shared_root) / "open-harnesses-v4" / "bin" / default_cmd
                if _safe_is_file(staged_v4) and os.access(staged_v4, os.X_OK):
                    return str(staged_v4)

    search_path = os.pathsep.join(
        [str(d) for d in _EXTRA_BIN_SEARCH_DIRS if _safe_is_dir(d)]
        + ([os.environ["PATH"]] if os.environ.get("PATH") else [])
    )
    return shutil.which(explicit or default_cmd, path=search_path)


def _wrap_with_setpriv(
    argv: list[str],
    uid: int | None,
    *,
    landlock_rules: Mapping[str, Any] | None = None,
    bootstrap_python: str | None = None,
) -> list[str]:
    from eta_runtime.landlock import wrap_isolated_command

    return wrap_isolated_command(
        argv,
        uid=uid,
        landlock_rules=landlock_rules,
        bootstrap_python=bootstrap_python,
    )


def _effective_max_turns(agent_cfg: Any, default: int = DEFAULT_MAX_TURNS) -> int:
    val = getattr(agent_cfg, "max_turns", None)
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return val
    return default


_TOKEN_BUDGET_EVENT: ContextVar[asyncio.Event | None] = ContextVar("_TOKEN_BUDGET_EVENT", default=None)


def set_episode_token_budget_event(event: asyncio.Event | None) -> Token[asyncio.Event | None]:
    """Bind the active episode's output-token-budget cutoff event for the current async task."""
    return _TOKEN_BUDGET_EVENT.set(event)


def reset_episode_token_budget_event(token: Token[asyncio.Event | None]) -> None:
    """Restore the prior output-token-budget cutoff event binding."""
    _TOKEN_BUDGET_EVENT.reset(token)


def get_episode_token_budget_event() -> asyncio.Event | None:
    """Return the active episode's output-token-budget cutoff event, if bound."""
    return _TOKEN_BUDGET_EVENT.get()


def _kill_harness(proc: asyncio.subprocess.Process, **kwargs: Any) -> None:
    kill_process_group(proc, **kwargs)


async def _run_deepseek_harness_sdk_minimal(
    *,
    argv: list[str],
    cwd: Path,
    env: dict[str, str],
    episode_id: str,
    provider: str,
    model_name: str,
    thinking: str,
    user_prompt: str,
    timeout_s: float,
    max_turns: int,
    events_out: Path,
    stderr_out: Path,
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    token_budget_event: asyncio.Event | None = None,
) -> tuple[bool, dict[str, Any]]:
    return await _runners.run_deepseek_sdk(
        argv=argv, cwd=cwd, env=env, episode_id=episode_id, provider=provider,
        model_name=model_name, thinking=thinking, user_prompt=user_prompt, timeout_s=timeout_s,
        max_turns=max_turns, events_out=events_out, stderr_out=stderr_out,
        max_tokens=max_tokens, kill=_kill_harness, token_budget_event=token_budget_event,
    )


def _resolve_context_window(
    model_cfg: Any,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve effective context window: ``ETA_HARNESS_CONTEXT_WINDOW`` -> ``model_cfg.max_total_tokens`` -> ``DEFAULT_CONTEXT_WINDOW``."""
    src_env = os.environ if env is None else env
    raw_env = src_env.get("ETA_HARNESS_CONTEXT_WINDOW")
    if raw_env is not None and str(raw_env).strip():
        try:
            parsed_env = int(str(raw_env).strip())
            if parsed_env > 0:
                return parsed_env
        except ValueError:
            pass
    if model_cfg is not None:
        raw_cfg = (
            model_cfg.get("max_total_tokens")
            if isinstance(model_cfg, Mapping)
            else getattr(model_cfg, "max_total_tokens", None)
        )
        if raw_cfg is not None and not isinstance(raw_cfg, bool):
            try:
                parsed_cfg = int(raw_cfg)
                if parsed_cfg > 0:
                    return parsed_cfg
            except (TypeError, ValueError):
                pass
    return DEFAULT_CONTEXT_WINDOW


_CLI_CONFIG_BUILDERS = {
    "codex": _configs.prepare_codex,
    "kimi_code": _configs.prepare_kimi,
    "opencode": _configs.prepare_opencode,
}


async def run_open_harness_against_gateway(
    *,
    harness: str,
    cfg: Any,
    episode_id: str,
    workspace_dir: Path,
    client_cfg_dir: Path,
    artifact_dir: Path,
    mcp_server_key: str,
    mcp_url: str,
    mcp_token: str,
    sys_prompt: str,
    user_prompt: str,
    py_bin: str,
    uid: int | None,
    tmp_dir: Path,
    extra_path_dirs: tuple[Path, ...] = (),
    extra_env: Mapping[str, str] | None = None,
    expected_mcp_tool_count: int | None = None,
    enable_landlock: bool = False,
    robot_sdk_dir: Path | None = None,
    extra_landlock_ro: Sequence[Path | str] = (),
    token_budget_event: asyncio.Event | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run a stock open harness under per-episode isolation."""
    if harness not in OPEN_MCP_HARNESSES:
        raise ValueError(f"Unsupported open harness {harness!r}; expected one of {OPEN_MCP_HARNESSES}")

    model_cfg = getattr(cfg.agent, "model", None)
    env_base_url = str(os.environ.get("OPENAI_BASE_URL", "")).strip()
    base_url = str(getattr(model_cfg, "base_url", None) or env_base_url)
    model_name = str(getattr(model_cfg, "model_name", None) or DEFAULT_OPEN_MODEL_NAME)
    from urllib.parse import urlparse

    _is_loopback = urlparse(base_url).hostname in ("127.0.0.1", "localhost", "::1")
    _env_matches = bool(env_base_url and env_base_url.rstrip("/") == base_url.rstrip("/"))
    api_key = str(
        getattr(model_cfg, "api_key", None)
        or (os.environ.get("OPENAI_API_KEY", "EMPTY") if (_env_matches or not _is_loopback) else "EMPTY")
    )
    timeout_s = float(getattr(cfg, "timeout_s", 300.0))
    config = _configs.HarnessConfig(
        client_cfg_dir=client_cfg_dir, workspace_dir=workspace_dir, tmp_dir=tmp_dir,
        provider="verl-gateway", base_url=base_url, model_name=model_name, api_key=api_key,
        thinking=str(getattr(cfg, "thinking", "medium")),
        max_turns=_effective_max_turns(cfg.agent, default=DEFAULT_MAX_TURNS),
        context_window=_resolve_context_window(model_cfg),
        http_timeout_ms=max(DEFAULT_HTTP_IDLE_TIMEOUT_MS, int((timeout_s + 300.0) * 1000)),
        mcp_server_key=mcp_server_key, mcp_url=mcp_url, mcp_token=mcp_token,
        sys_prompt=sys_prompt, user_prompt=user_prompt,
    )
    dsh_max_tokens = _deepseek_effective_max_tokens(config.context_window, DEFAULT_MAX_OUTPUT_TOKENS)
    home_dir = workspace_dir / ".home"
    home_dir.mkdir(parents=True, exist_ok=True)

    if harness == "pi" and expected_mcp_tool_count is None:
        tools = await probe_mcp_http_tools(mcp_url, mcp_token, timeout_s=3.0, require_non_empty=False)
        expected_mcp_tool_count = len(tools)
    command = _HARNESS_BINARY_NAMES[harness]
    cfg_key = f"{command}_bin"
    bin_path = resolve_harness_bin(harness, getattr(cfg, cfg_key, command)) or getattr(cfg, cfg_key, command)
    if harness == "pi":
        launch = _configs.prepare_pi(
            config, bin_path, min_mcp_tools=max(1, int(expected_mcp_tool_count)), timeout_s=timeout_s,
            shutil=shutil, sanitizer_candidates=PI_VL_SANITIZER_CANDIDATES,
            compaction_candidates=PI_CACHED_COMPACTION_CANDIDATES,
        )
    elif harness == "deepseek_harness":
        launch = _configs.prepare_deepseek(config, bin_path, dsh_max_tokens)
    else:
        launch = _CLI_CONFIG_BUILDERS[harness](config, bin_path)

    if uid is not None:
        chown_tree(client_cfg_dir, uid)
        chown_tree(home_dir, uid)
        if harness == "deepseek_harness":
            chown_tree(tmp_dir, uid)
            tmp_dir.chmod(0o700)
    merged_extra_env = dict(launch.env)
    if extra_env:
        merged_extra_env.update({str(k): str(v) for k, v in extra_env.items()})
    if robot_sdk_dir is not None:
        from eta_runtime.landlock import robot_sdk_pythonpath_entries

        cur_pp = merged_extra_env.get("PYTHONPATH") or os.environ.get("PYTHONPATH", "")
        pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
        for sdk_entry in robot_sdk_pythonpath_entries(robot_sdk_dir):
            if sdk_entry not in pp_parts:
                pp_parts.append(sdk_entry)
        merged_extra_env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    launch.env = build_child_env(
        base_env=os.environ, py_bin=py_bin, home_dir=home_dir, tmp_dir=tmp_dir,
        extra_env=merged_extra_env, extra_path_dirs=(*_staged_path_dirs(), *extra_path_dirs),
    )
    landlock_rules = None
    use_landlock = enable_landlock
    if use_landlock:
        from eta_runtime.landlock import (
            build_episode_landlock_rules,
            ensure_landlock_abi1_link_shim,
            landlock_abi_version,
        )

        extra_ro_list = list(extra_landlock_ro)
        dsh_shim_active = False
        ll_abi = landlock_abi_version()
        if harness == "deepseek_harness" and ll_abi >= 1:
            # Keep full kernel Landlock (READ_FILE + READ_DIR) ON for deepseek_harness by preloading
            # our scoped DSH_HOME shim: (1) ABI v1 cross-dir link(2) EXDEV -> same-dir atomic copy+link,
            # (2) all ABIs strict DSH_HOME-ancestor O_RDONLY (non-O_DIRECTORY) fsync redirect.
            shim_path = ensure_landlock_abi1_link_shim()
            if shim_path is not None:
                prev_preload = str(launch.env.get("LD_PRELOAD") or "").strip()
                launch.env["LD_PRELOAD"] = f"{shim_path}:{prev_preload}" if prev_preload else str(shim_path)
                extra_ro_list.append(shim_path)
                dsh_shim_active = True
            elif ll_abi == 1 and uid is not None:
                use_landlock = False
        if use_landlock:
            landlock_rules = build_episode_landlock_rules(
                workspace_dir=workspace_dir,
                tmp_dir=tmp_dir,
                client_cfg_dir=client_cfg_dir,
                py_bin=py_bin,
                bin_path=str(bin_path),
                robot_sdk_dir=robot_sdk_dir,
                env=launch.env,
                extra_ro=extra_ro_list,
                allow_dir_open=(harness == "deepseek_harness" and not dsh_shim_active),
            )
    launch.argv = _wrap_with_setpriv(
        launch.argv,
        uid,
        landlock_rules=landlock_rules,
        bootstrap_python=py_bin if use_landlock else None,
    )
    events_out = artifact_dir / EVENT_LOG_FILENAMES[harness]
    stderr_out = artifact_dir / f"{harness}.stderr.log"

    eff_budget_event = token_budget_event if token_budget_event is not None else get_episode_token_budget_event()
    try:
        if harness == "deepseek_harness":
            return await _run_deepseek_harness_sdk_minimal(
                argv=launch.argv, cwd=workspace_dir, env=launch.env, episode_id=episode_id,
                provider=config.provider, model_name=model_name, thinking=config.thinking,
                user_prompt=user_prompt, timeout_s=timeout_s, max_turns=config.max_turns,
                events_out=events_out, stderr_out=stderr_out, max_tokens=dsh_max_tokens,
                token_budget_event=eff_budget_event,
            )
        return await _runners.run_cli(
            harness, launch, config, timeout_s=timeout_s, events_out=events_out, stderr_out=stderr_out,
            kill=_kill_harness, inspect_kimi_wire=inspect_kimi_wire_mcp_tools,
            token_budget_event=eff_budget_event,
        )
    finally:
        if uid is not None:
            await asyncio.to_thread(_sweep_uid_processes, uid)
            _sweep_uid_tmp_entries(uid)
        for path in config.secret_files:
            path.unlink(missing_ok=True)


def register_open_harness_agents() -> None:
    """No-op hook retained for optional external agent-registry integrations."""
    return
