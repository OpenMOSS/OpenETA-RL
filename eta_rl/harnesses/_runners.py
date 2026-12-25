"""Subprocess lifecycle and result handling for the open harnesses."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

from eta_rl.harnesses._configs import HarnessConfig, HarnessLaunch
from eta_rl.harnesses._events import (
    _GATEWAY_PAUSE_ERROR_RE,
    _PauseState,
    _classify_dsh_event,
    _extract_jsonrpc_error,
    _pause_result,
    detect_gateway_pause_abort,
    parse_harness_event_stats,
    scan_cli_events,
)


async def _kill_and_wait(
    proc: asyncio.subprocess.Process, kill: Callable[..., None], *, grace_s: float | None = None,
    wait_if_exited: bool = True,
) -> int:
    if grace_s is None:
        await asyncio.to_thread(kill, proc)
    else:
        await asyncio.to_thread(kill, proc, grace_s=grace_s)
    if wait_if_exited or proc.returncode is None:
        return await proc.wait()
    return proc.returncode


def _result(
    exit_code: int, stats: dict[str, int], reason: str, pause: dict[str, Any],
    **details: Any,
) -> tuple[bool, dict[str, Any]]:
    info: dict[str, Any] = {
        "exit_code": exit_code, "timed_out": reason == "timeout", **stats, "termination_reason": reason, **details,
    }
    if pause["gateway_paused"]:
        info["gateway_paused"] = True
        if pause.get("error_message"):
            info["gateway_pause_error"] = pause["error_message"]
    return reason == "completed", info


class _TokenBudgetExhausted(Exception):
    pass


async def _wait_with_budget(
    awaitable: Any,
    *,
    timeout: float,
    budget_event: asyncio.Event | None,
) -> Any:
    """Await *awaitable* racing against both *timeout* and *budget_event*."""
    if budget_event is None:
        return await asyncio.wait_for(awaitable, timeout=timeout)
    if budget_event.is_set():
        if asyncio.iscoroutine(awaitable):
            awaitable.close()
        raise _TokenBudgetExhausted()
    main_task = asyncio.ensure_future(awaitable)
    budget_task = asyncio.create_task(budget_event.wait())
    try:
        done, pending = await asyncio.wait(
            {main_task, budget_task},
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if not done:
            raise asyncio.TimeoutError
        if budget_task in done and main_task not in done:
            raise _TokenBudgetExhausted()
        if main_task in done:
            res = main_task.result()
            if budget_task in done and isinstance(res, int) and res != 0:
                raise _TokenBudgetExhausted()
            return res
        raise _TokenBudgetExhausted()
    except BaseException:
        for task in (main_task, budget_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(main_task, budget_task, return_exceptions=True)
        raise


async def run_cli(
    harness: str, launch: HarnessLaunch, cfg: HarnessConfig, *,
    timeout_s: float, events_out: Path, stderr_out: Path,
    kill: Callable[..., None], inspect_kimi_wire: Callable[..., dict[str, Any]],
    kimi_mcp_poll_s: float = 5.0,
    token_budget_event: asyncio.Event | None = None,
) -> tuple[bool, dict[str, Any]]:
    timed_out = False
    budget_exhausted = False
    kimi_wire: dict[str, Any] | None = None
    watch_kimi_mcp = harness == "kimi_code" and bool(str(cfg.mcp_url or "").strip())
    with events_out.open("wb") as out_f, stderr_out.open("wb") as err_f:
        proc = await asyncio.create_subprocess_exec(
            *launch.argv, cwd=cfg.workspace_dir, env=launch.env,
            stdin=asyncio.subprocess.PIPE if launch.stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=out_f, stderr=err_f, start_new_session=True,
        )
        try:
            if launch.stdin is not None and proc.stdin is not None:
                proc.stdin.write(launch.stdin)
                await proc.stdin.drain()
                proc.stdin.close()
            if not watch_kimi_mcp:
                exit_code = await _wait_with_budget(
                    proc.wait(), timeout=timeout_s, budget_event=token_budget_event,
                )
            else:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + float(timeout_s)
                poll_interval = max(0.05, float(kimi_mcp_poll_s))
                checked_ok = False
                exit_code = 0
                while True:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    wait_slice = remaining if checked_ok else min(remaining, poll_interval)
                    try:
                        exit_code = await _wait_with_budget(
                            proc.wait(), timeout=wait_slice, budget_event=token_budget_event,
                        )
                        break
                    except asyncio.TimeoutError:
                        if checked_ok or (deadline - loop.time()) <= 0:
                            raise
                        probe = await asyncio.to_thread(
                            inspect_kimi_wire, cfg.client_cfg_dir / "kimi_home", cfg.mcp_server_key,
                            desk=cfg.workspace_dir.parent,
                        )
                        if probe.get("snapshot_count", 0) > 0:
                            kimi_wire = probe
                            if probe.get("missing_mcp_on_turn1"):
                                exit_code = await _kill_and_wait(proc, kill)
                                break
                            checked_ok = True
        except _TokenBudgetExhausted:
            budget_exhausted = True
            exit_code = await _kill_and_wait(proc, kill)
        except (asyncio.TimeoutError, TimeoutError):
            timed_out = True
            exit_code = await _kill_and_wait(proc, kill)
        except BaseException:
            await _kill_and_wait(proc, kill, wait_if_exited=False)
            raise

    if timed_out or budget_exhausted:
        stats, pause = parse_harness_event_stats(harness, events_out), _pause_result()
    else:
        stats, pause = scan_cli_events(harness, events_out, stderr_out, exit_code)
    if watch_kimi_mcp and (kimi_wire is None or not kimi_wire.get("missing_mcp_on_turn1")):
        kimi_wire = await asyncio.to_thread(
            inspect_kimi_wire, cfg.client_cfg_dir / "kimi_home", cfg.mcp_server_key,
            desk=cfg.workspace_dir.parent,
        )
    missing_mcp = bool(kimi_wire and kimi_wire.get("missing_mcp_on_turn1"))
    if budget_exhausted:
        reason = "token_budget_exhausted"
    elif timed_out:
        reason = "timeout"
    elif pause["gateway_paused"]:
        reason = "gateway_paused"
    elif missing_mcp:
        reason = "harness_invalid"
    else:
        reason = "completed" if exit_code == 0 else "error"
    extra_details: dict[str, Any] = {}
    if budget_exhausted:
        extra_details["token_budget_exhausted"] = True
    if missing_mcp and kimi_wire is not None:
        invalid_reason = f"kimi_code_missing_mcp_tools_in_snapshot(tools={kimi_wire['first_snapshot_tools']})"
        if errors := kimi_wire.get("mcp_server_failed_errors"):
            invalid_reason += f"; mcp_server_failed={errors[0]}"
        return _result(
            exit_code, stats, reason, pause, harness_invalid=True, harness_invalid_reason=invalid_reason,
            **extra_details,
        )
    return _result(exit_code, stats, reason, pause, **extra_details)


class _MaxTurnsReached(Exception):
    pass


class _RpcError(Exception):
    pass


class _DeepSeekSession:
    def __init__(self, proc: asyncio.subprocess.Process, events: BinaryIO, max_turns: int) -> None:
        assert proc.stdin is not None and proc.stdout is not None
        self.stdin = proc.stdin
        self.stdout = proc.stdout
        self.events = events
        self.max_turns = max_turns
        self.steps = 0
        self.num_tool_calls = 0
        self.max_turns_hit = False
        self.rpc_error: str | None = None
        self.pause = _PauseState()
        self.shutdown_sent = False
        self.dsh_image_storage_rejected = False

    async def send(self, req_id: str, method: str, params: dict[str, Any] | None = None) -> None:
        frame: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "id": req_id}
        if params is not None:
            frame["params"] = params
        self.stdin.write((json.dumps(frame, ensure_ascii=False) + "\n").encode("utf-8"))
        await self.stdin.drain()

    async def read_until(self, target_id: str, *, check_max_turns: bool = True) -> None:
        while True:
            raw = await self.stdout.readline()
            if not raw:
                raise EOFError(f"deepseek-harness stdout closed while waiting for rpc id={target_id}")
            self.events.write(raw)
            self.events.flush()
            try:
                msg = json.loads(raw.decode("utf-8", errors="replace").strip())
            except json.JSONDecodeError:
                continue
            if "error" in msg and msg["error"] is not None:
                self.rpc_error = _extract_jsonrpc_error(msg) or str(msg["error"])
                if msg.get("id") == target_id:
                    raise _RpcError(self.rpc_error)
            if msg.get("id") == target_id:
                return
            if msg.get("method") != "session.event":
                continue
            ev = (msg.get("params") or {}).get("event") or {}
            ev_type = str(ev.get("type") or "")
            self.pause.apply(*_classify_dsh_event(ev, ev_type))
            if ev_type == "step/end":
                self.steps += 1
                if check_max_turns and self.max_turns > 0 and self.steps >= self.max_turns:
                    self.max_turns_hit = True
                    raise _MaxTurnsReached()
            elif ev_type == "tool/call":
                self.num_tool_calls += 1
            elif ev_type == "tool/result" and not self.dsh_image_storage_rejected:
                content = ((ev.get("data") or {}).get("message") or {}).get("content")
                if _has_dsh_image_storage_rejection(content):
                    self.dsh_image_storage_rejected = True

    async def shutdown(self) -> None:
        if self.shutdown_sent:
            return
        self.shutdown_sent = True
        try:
            await self.send("shutdown", "shutdown")
            await asyncio.wait_for(self.read_until("shutdown", check_max_turns=False), timeout=5.0)
        except (asyncio.TimeoutError, TimeoutError, OSError, EOFError, _RpcError):
            pass
        finally:
            with contextlib.suppress(OSError):
                self.stdin.close()

    async def drive(self, init_params: dict[str, Any], episode_id: str, user_prompt: str) -> None:
        try:
            await self.send("init", "initialize", init_params)
            await self.read_until("init", check_max_turns=False)
            await self.send("prompt", "session/prompt", {
                "sessionId": episode_id, "contentBlocks": [{"type": "text", "text": user_prompt}],
            })
            await self.read_until("prompt")
            await self.send("wait", "session/wait", {"sessionId": episode_id})
            await self.read_until("wait")
        except (_MaxTurnsReached, _RpcError):
            pass
        await self.shutdown()


_DSH_IMAGE_STORAGE_REJECTED_PREFIX = "[image unavailable: "
_DSH_IMAGE_STORAGE_REJECTED_SUFFIX = (
    "; durable image storage rejected the result; raw image data remains available to programmatic callers]"
)


def _has_dsh_image_storage_rejection(content: Any) -> bool:
    """Return True if a dsh tool/result content payload contains the durable-image-storage diagnostic."""
    def _matches(text: str) -> bool:
        return _DSH_IMAGE_STORAGE_REJECTED_PREFIX in text and _DSH_IMAGE_STORAGE_REJECTED_SUFFIX in text

    if isinstance(content, str):
        return _matches(content)
    if not isinstance(content, list):
        return False
    return any(
        isinstance(block, dict)
        and block.get("type") == "text"
        and _matches(str(block.get("text") or ""))
        for block in content
    )


def _deepseek_result(
    session: _DeepSeekSession, events_out: Path, stderr_out: Path, exit_code: int,
    timed_out: bool, transport_error: str | None, *, budget_exhausted: bool = False,
) -> tuple[bool, dict[str, Any]]:
    pause = _pause_result() if (timed_out or budget_exhausted) else detect_gateway_pause_abort(
        "deepseek_harness", events_out, stderr_path=stderr_out, exit_code=exit_code,
    )
    pending = session.pause.pending
    rpc_error = session.rpc_error
    if (
        not pause["gateway_paused"] and not timed_out and not budget_exhausted and session.max_turns_hit
        and session.pause.terminal is None
        and pending is not None and _GATEWAY_PAUSE_ERROR_RE.search(pending)
        and (rpc_error is None or _GATEWAY_PAUSE_ERROR_RE.search(rpc_error))
    ):
        pause = _pause_result(pending)
    dsh_image_store_broken = bool(getattr(session, "dsh_image_storage_rejected", False))
    if budget_exhausted:
        reason = "token_budget_exhausted"
    elif timed_out:
        reason = "timeout"
    elif pause["gateway_paused"]:
        reason = "gateway_paused"
    elif dsh_image_store_broken:
        reason = "harness_invalid"
    elif rpc_error is not None or session.pause.terminal is not None:
        reason = "error"
    elif session.max_turns_hit:
        reason = "max_turns"
    else:
        reason = "completed" if exit_code == 0 else "error"
    stats = (
        parse_harness_event_stats("deepseek_harness", events_out)
        if budget_exhausted
        else {"steps": session.steps, "num_tool_calls": session.num_tool_calls}
    )
    details: dict[str, Any] = {}
    if budget_exhausted:
        details["token_budget_exhausted"] = True
    if dsh_image_store_broken:
        details["harness_invalid"] = True
        details["harness_invalid_reason"] = "dsh_durable_image_storage_rejected"
    finished, info = _result(exit_code, stats, reason, pause, **details)
    if rpc_error:
        info["rpc_error"] = rpc_error
    if transport_error:
        info["transport_error"] = transport_error
    return finished, info


async def run_deepseek_sdk(
    *,
    argv: list[str], cwd: Path, env: dict[str, str], episode_id: str, provider: str,
    model_name: str, thinking: str, user_prompt: str, timeout_s: float, max_turns: int,
    events_out: Path, stderr_out: Path, max_tokens: int, kill: Callable[..., None],
    token_budget_event: asyncio.Event | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run the DeepSeek sdk-minimal profile over stdio NDJSON JSON-RPC."""
    timed_out = False
    budget_exhausted = False
    transport_error = None
    with events_out.open("wb") as ev_f, stderr_out.open("wb") as err_f:
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=err_f, start_new_session=True, limit=16 * 1024 * 1024,
        )
        session = _DeepSeekSession(proc, ev_f, max_turns)
        try:
            init = {"cwd": str(cwd), "provider": provider, "model": model_name, "maxTokens": int(max_tokens)}
            if thinking in ("low", "medium", "high", "minimal"):
                init["reasoningEffort"] = thinking
            await _wait_with_budget(
                session.drive(init, episode_id, user_prompt),
                timeout=timeout_s,
                budget_event=token_budget_event,
            )
            try:
                exit_code = await asyncio.wait_for(proc.wait(), timeout=10.0)
            except (asyncio.TimeoutError, TimeoutError):
                await _kill_and_wait(proc, kill, grace_s=6.0)
                exit_code = 0
        except _TokenBudgetExhausted:
            budget_exhausted = True
            exit_code = await _kill_and_wait(proc, kill, grace_s=6.0)
        except (asyncio.TimeoutError, TimeoutError):
            timed_out = not session.max_turns_hit
            if session.max_turns_hit:
                await session.shutdown()
            exit_code = await _kill_and_wait(proc, kill, grace_s=6.0)
        except asyncio.CancelledError:
            await _kill_and_wait(proc, kill, grace_s=6.0, wait_if_exited=False)
            raise
        except Exception as exc:
            if isinstance(exc, (EOFError, BrokenPipeError, ConnectionResetError)):
                transport_error = type(exc).__name__
            if not session.rpc_error:
                session.rpc_error = f"{type(exc).__name__}: {exc}"
            exit_code = await _kill_and_wait(proc, kill, grace_s=6.0)
    return _deepseek_result(
        session, events_out, stderr_out, exit_code, timed_out, transport_error,
        budget_exhausted=budget_exhausted,
    )
