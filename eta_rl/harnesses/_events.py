"""Streaming counts and gateway-pause attribution for open-harness logs."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eta_rl.contracts.catalog import OPEN_HARNESSES


EVENT_LOG_FILENAMES = {name: f"{name}.events.jsonl" for name in OPEN_HARNESSES}


def _jsonl_events(path: Path | None) -> Iterator[dict[str, Any]]:
    if path is None or not path.is_file():
        return
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict):
                yield ev


def _dsh_inner(ev: Mapping[str, Any]) -> Mapping[str, Any]:
    params = ev.get("params")
    inner = params.get("event") if isinstance(params, Mapping) else None
    return inner if isinstance(inner, Mapping) else ev


@dataclass
class _EventCounts:
    steps: int = 0
    tools: int = 0
    pi_assistant_ends: int = 0
    codex_fallback_steps: int = 0

    def record(self, harness: str, ev: Mapping[str, Any]) -> None:
        ev_type = str(ev.get("type") or "")
        if harness == "pi":
            if ev_type == "turn_end":
                self.steps += 1
            elif ev_type == "message_end":
                msg = ev.get("message")
                if isinstance(msg, Mapping) and msg.get("role") == "assistant":
                    self.pi_assistant_ends += 1
            elif ev_type in ("tool_execution_start", "tool_call"):
                self.tools += 1
        elif harness == "codex":
            if ev_type == "turn.completed":
                self.codex_fallback_steps += 1
                return
            item = ev.get("item")
            if not isinstance(item, Mapping):
                return
            if ev_type == "item.completed" and item.get("type") == "agent_message":
                self.steps += 1
            elif ev_type == "item.completed" and item.get("type") in ("mcp_tool_call", "command_execution", "file_change"):
                self.codex_fallback_steps += 1
            elif ev_type == "item.started" and item.get("type") in ("mcp_tool_call", "command_execution", "file_change"):
                self.tools += 1
        elif harness == "kimi_code" and ev.get("role") == "assistant":
            self.steps += 1
            tcs = ev.get("tool_calls")
            if isinstance(tcs, list):
                self.tools += len(tcs)
        elif harness == "opencode":
            self.steps += ev_type == "step_finish"
            self.tools += ev_type == "tool_use"
        elif harness == "deepseek_harness":
            ev_type = str(_dsh_inner(ev).get("type") or "")
            self.steps += ev_type == "step/end"
            self.tools += ev_type == "tool/call"

    def as_dict(self) -> dict[str, int]:
        return {"steps": max(self.steps, self.codex_fallback_steps) or self.pi_assistant_ends, "num_tool_calls": self.tools}


_GATEWAY_PAUSE_ERROR_RE = re.compile(
    r"Generation is paused|RetryableRequestError|generation\s+paused|"
    r"paused\s+(?:for|during)\s+weight[-_\s]?sync|weight[-_\s]?sync\s+pause",
    re.IGNORECASE,
)


_DSH_TURN_END_RECOVERED_KINDS = {"completed", "complete", "stop", "end_turn", "done", "success"}
_DSH_NON_RECOVERY_FINISH_KINDS = {
    "error", "aborted", "cancelled", "canceled", "interrupted", "shutdown",
    "timeout", "timed_out", "max_turns", "max_steps", "",
}


def _classify_dsh_event(inner: Mapping[str, Any], ev_type: str) -> tuple[str, str | None]:
    """Return ``(kind, error_message_or_none)`` for one DeepSeek Harness event.

    Pending retry errors survive cleanup steps and incomplete turns.
    """
    data = inner.get("data") if isinstance(inner.get("data"), Mapping) else {}
    if ev_type in ("turn/end", "step/end"):
        reason = data.get("reason") if isinstance(data.get("reason"), Mapping) else {}
        r_kind = reason.get("kind")
        if ev_type == "turn/end":
            r_kind = str(r_kind or "").strip().lower()
        if r_kind == "error":
            err_obj = reason.get("error") if isinstance(reason.get("error"), Mapping) else {}
            msg = err_obj.get("message") or reason.get("message") or reason
            return "terminal_error", str(msg or "")
        if ev_type == "step/end" and data.get("error") is not None:
            return "terminal_error", str(data.get("error"))
        if ev_type == "turn/end" and r_kind in _DSH_TURN_END_RECOVERED_KINDS:
            return "recovered", None
        return "ignore", None
    if ev_type == "assistant/attempt":
        stream = data.get("stream")
        if isinstance(stream, list):
            for chunk_wrap in stream:
                if not isinstance(chunk_wrap, Mapping):
                    continue
                chunk = chunk_wrap.get("chunk") if isinstance(chunk_wrap.get("chunk"), Mapping) else {}
                if chunk.get("type") == "finish":
                    reason = chunk.get("reason") if isinstance(chunk.get("reason"), Mapping) else {}
                    r_kind = str(reason.get("kind") or "").strip().lower()
                    if r_kind == "error":
                        failure = reason.get("failure") if isinstance(reason.get("failure"), Mapping) else {}
                        msg = failure.get("message") or reason.get("message") or reason
                        return "retry_error", str(msg or "")
                    if r_kind not in _DSH_NON_RECOVERY_FINISH_KINDS:
                        return "recovered", None
        return "ignore", None
    if ev_type == "tool/call":
        return "recovered", None
    if ev_type == "assistant/message":
        txt = data.get("text") or data.get("content")
        if isinstance(txt, str) and txt.strip():
            return "recovered", None
    return "ignore", None


def _extract_opencode_error(ev: Mapping[str, Any]) -> str | None:
    """Extract full text from an OpenCode structured error payload (including nested ``data.responseBody``)."""
    parts: list[str] = []

    def _collect(obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, str):
            s = obj.strip()
            if s and s not in parts:
                parts.append(s)
            return
        if isinstance(obj, Mapping):
            data = obj.get("data")
            if isinstance(data, Mapping):
                for k in ("message", "responseBody", "body", "detail", "error"):
                    _collect(data.get(k))
            for k in ("message", "name", "detail", "error"):
                if k in obj:
                    _collect(obj.get(k))
            if not parts and obj:
                try:
                    parts.append(json.dumps(dict(obj), ensure_ascii=False))
                except TypeError:
                    parts.append(str(obj))

    part = ev.get("part") if isinstance(ev.get("part"), Mapping) else {}
    if ev.get("error") is not None:
        _collect(ev.get("error"))
    if part.get("error") is not None:
        _collect(part.get("error"))
    if str(ev.get("type") or "") == "error" and ev.get("message") is not None:
        _collect(ev.get("message"))
    return " | ".join(parts) if parts else None


def _extract_jsonrpc_error(ev: Mapping[str, Any]) -> str | None:
    """Extract error string from a JSON-RPC error response frame, if present."""
    if "error" not in ev or ev["error"] is None:
        return None
    err = ev["error"]
    if isinstance(err, Mapping):
        bits = [
            str(err[k])
            for k in ("message", "data", "code")
            if err.get(k) is not None and str(err.get(k)).strip()
        ]
        return " | ".join(bits) if bits else json.dumps(dict(err), ensure_ascii=False)
    return str(err)


def _retry_pause(message: str) -> tuple[str, str | None]:
    return ("retry_error", message) if _GATEWAY_PAUSE_ERROR_RE.search(message) else ("ignore", None)


def _pi_pause_event(ev: Mapping[str, Any], ev_type: str) -> tuple[str, str | None]:
    if ev_type in ("turn_end", "message_end"):
        msg = ev.get("message")
        if isinstance(msg, Mapping) and msg.get("role") == "assistant":
            if msg.get("stopReason") == "error" or msg.get("errorMessage"):
                return "terminal_error", str(msg.get("errorMessage") or "")
            return "recovered", None
    elif ev_type == "auto_retry_start":
        return _retry_pause(str(ev.get("errorMessage") or ev.get("message") or ""))
    elif ev_type == "auto_retry_end" and ev.get("success") is True:
        return "retry_succeeded", None
    elif ev_type == "tool_execution_start":
        return "recovered", None
    return "ignore", None


def _codex_pause_event(ev: Mapping[str, Any], ev_type: str, pending: str | None) -> tuple[str, str | None]:
    if ev_type == "turn.completed":
        return "recovered", None
    if ev_type in ("item.started", "item.completed"):
        item = ev.get("item") if isinstance(ev.get("item"), Mapping) else {}
        item_type = str(item.get("type") or "").lower()
        if item_type in ("command_execution", "mcp_tool_call", "file_change", "web_search"):
            return "recovered", None
        if item_type == "agent_message" and str(item.get("text") or "").strip():
            return "recovered", None
    if ev_type in ("error", "turn.failed"):
        err = ev.get("error") if isinstance(ev.get("error"), Mapping) else {}
        msg = str(ev.get("message") or err.get("message") or "")
        if ev_type == "error":
            return _retry_pause(msg)
        if pending and not _GATEWAY_PAUSE_ERROR_RE.search(msg) and (
            not msg or any(k in msg.lower() for k in ("reconnect", "retry", "stream disconnected", "exceeded retry"))
        ):
            msg = pending
        return "terminal_error", msg
    return "ignore", None


def _kimi_pause_event(ev: Mapping[str, Any], ev_type: str) -> tuple[str, str | None]:
    role = ev.get("role")
    retrying = role == "meta" and ev_type == "turn.step.retrying"
    if retrying or role == "error" or ev_type == "error":
        err = ev.get("error") if isinstance(ev.get("error"), Mapping) else {}
        message = str(ev.get("error_message") or ev.get("message") or err.get("message") or ev.get("error") or "")
        return _retry_pause(message) if retrying else ("terminal_error", message)
    if role == "assistant":
        err_obj = ev.get("error")
        if err_obj is not None:
            return "terminal_error", str(err_obj.get("message") or err_obj) if isinstance(err_obj, Mapping) else str(err_obj)
        if ev.get("content") or ev.get("tool_calls"):
            return "recovered", None
    return "ignore", None


def _opencode_pause_event(ev: Mapping[str, Any], ev_type: str) -> tuple[str, str | None]:
    if ev_type not in ("error", "step_finish", "tool_use", "text"):
        return "ignore", None
    error = _extract_opencode_error(ev)
    if ev_type == "error":
        return "terminal_error", error or ""
    if error:
        return "terminal_error", error
    if ev_type == "step_finish":
        part = ev.get("part") if isinstance(ev.get("part"), Mapping) else {}
        reason = str(part.get("reason") or "")
        if reason.lower() == "error":
            return "terminal_error", reason
    return "recovered", None


@dataclass
class _PauseState:
    pending: str | None = None
    terminal: str | None = None

    def apply(self, kind: str, message: str | None) -> None:
        if kind == "retry_error":
            self.pending = message or ""
        elif kind == "terminal_error":
            self.terminal = message or ""
            self.pending = None
        elif kind == "recovered":
            self.terminal = self.pending = None
        elif kind == "retry_succeeded":
            self.pending = None

    def record(self, harness: str, ev: Mapping[str, Any]) -> None:
        ev_type = str(ev.get("type") or "")
        if harness == "pi":
            self.apply(*_pi_pause_event(ev, ev_type))
        elif harness == "codex":
            self.apply(*_codex_pause_event(ev, ev_type, self.pending))
        elif harness == "kimi_code":
            self.apply(*_kimi_pause_event(ev, ev_type))
        elif harness == "opencode":
            self.apply(*_opencode_pause_event(ev, ev_type))
        elif harness == "deepseek_harness":
            rpc_error = _extract_jsonrpc_error(ev)
            if rpc_error is not None:
                self.apply("terminal_error", rpc_error)
            else:
                inner = _dsh_inner(ev)
                self.apply(*_classify_dsh_event(inner, str(inner.get("type") or "")))


def _pause_result(message: str | None = None) -> dict[str, Any]:
    return {"gateway_paused": message is not None, "error_message": message[:400] if message is not None else None}


def _finish_pause(
    state: _PauseState, events_seen: bool, stderr_path: Path | str | None, exit_code: int | None,
) -> dict[str, Any]:
    # A terminal error takes precedence over retry and stderr evidence.
    if state.terminal is not None:
        return _pause_result(state.terminal if _GATEWAY_PAUSE_ERROR_RE.search(state.terminal) else None)

    path = Path(stderr_path) if stderr_path is not None else None
    stderr = ""
    if path is not None and path.is_file() and (
        (exit_code is not None and int(exit_code) != 0) or not events_seen or state.pending is not None
    ):
        try:
            with path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 65536))
                stderr = fh.read().decode("utf-8", errors="replace")
        except OSError:
            stderr = ""
        match = _GATEWAY_PAUSE_ERROR_RE.search(stderr)
        if match is not None:
            return _pause_result(stderr[max(0, match.start() - 60):match.end() + 200].strip())

    if state.pending is not None and _GATEWAY_PAUSE_ERROR_RE.search(state.pending):
        if exit_code is not None and int(exit_code) != 0 and stderr.strip():
            return _pause_result()
        return _pause_result(state.pending)
    return _pause_result()


def parse_harness_event_stats(harness: str, events_path: Path) -> dict[str, int]:
    """Count completed steps and tool calls across supported open-harness JSONL event logs."""
    counts = _EventCounts()
    for event in _jsonl_events(events_path):
        counts.record(harness, event)
    return counts.as_dict()


def detect_gateway_pause_abort(
    harness: str,
    events_path: Path | str | None,
    *,
    stderr_path: Path | str | None = None,
    exit_code: int | None = None,
) -> dict[str, Any]:
    """Detect terminal gateway weight-sync pauses while tracking retries and recovery."""
    path = Path(events_path) if events_path is not None else None
    return _scan_pause(harness, path, stderr_path, exit_code)


def scan_cli_events(
    harness: str, events_path: Path, stderr_path: Path, exit_code: int,
) -> tuple[dict[str, int], dict[str, Any]]:
    counts = _EventCounts()
    pause = _scan_pause(harness, events_path, stderr_path, exit_code, counts)
    return counts.as_dict(), pause


def _scan_pause(
    harness: str, events_path: Path | None, stderr_path: Path | str | None,
    exit_code: int | None, counts: _EventCounts | None = None,
) -> dict[str, Any]:
    state = _PauseState()
    events_seen = False
    for event in _jsonl_events(events_path):
        events_seen = True
        if counts is not None:
            counts.record(harness, event)
        state.record(harness, event)
    return _finish_pause(state, events_seen, stderr_path, exit_code)
