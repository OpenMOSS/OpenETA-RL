"""Stdlib UTF-8 JSON-Lines wire protocol shared by NUC server and PC2 client.

Zero third-party dependencies. Enforces frame size cap, finite-number strictness,
and duplicate-key rejection on decode.
"""

from __future__ import annotations

import json
import math
from typing import Any

PROTOCOL_VERSION = 1
MAX_LINE_BYTES = 65536  # 64 KiB inclusive of trailing newline

VALID_OPS = frozenset(
    (
        "get_capabilities",
        "state",
        "configure",
        "start",
        "update",
        "renew",
        "stop",
        "arm",
        "disarm",
        "clear_fault",
    )
)


class WireError(ValueError):
    """Raised on malformed, oversized, non-finite, or duplicate-key JSON-Lines frames."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise WireError(f"duplicate JSON key {key!r}")
        out[key] = val
    return out


def _reject_nonfinite_constant(token: str) -> Any:
    raise WireError(f"non-finite JSON constant {token!r} is forbidden")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise WireError(f"non-finite JSON float {token!r} is forbidden")
    return val


def sanitize_wire_value(val: Any) -> Any:
    """Recursively convert numpy-like scalars/arrays into strict finite JSON primitives."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise WireError(f"non-finite float {val!r} cannot be encoded")
        return 0.0 if val == 0.0 else val
    if hasattr(val, "tolist") and callable(val.tolist):
        return sanitize_wire_value(val.tolist())
    if isinstance(val, dict):
        return {str(k): sanitize_wire_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_wire_value(x) for x in val]
    raise WireError(f"unsupported wire type {type(val).__name__}")


def encode_message(msg: dict[str, Any]) -> bytes:
    """Encode a dict into a single newline-terminated UTF-8 JSON frame (<= 64 KiB)."""
    if not isinstance(msg, dict):
        raise WireError(f"message must be a dict, got {type(msg).__name__}")
    clean = sanitize_wire_value(msg)
    raw = (json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    if len(raw) > MAX_LINE_BYTES:
        raise WireError(f"encoded frame {len(raw)} bytes exceeds MAX_LINE_BYTES={MAX_LINE_BYTES}")
    return raw


def decode_message(line: bytes | str) -> dict[str, Any]:
    """Decode one JSON-Lines frame strictly rejecting non-finite numbers and duplicate keys."""
    if isinstance(line, str):
        raw = line.encode("utf-8")
    else:
        raw = bytes(line)
    if len(raw) > MAX_LINE_BYTES:
        raise WireError(f"incoming frame {len(raw)} bytes exceeds MAX_LINE_BYTES={MAX_LINE_BYTES}")
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise WireError(f"invalid UTF-8 frame: {exc}") from exc
    if not text:
        raise WireError("empty frame")
    try:
        obj = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
            parse_float=_parse_finite_float,
        )
    except WireError:
        raise
    except json.JSONDecodeError as exc:
        raise WireError(f"invalid JSON frame: {exc}") from exc
    if not isinstance(obj, dict):
        raise WireError(f"JSON frame must decode to object, got {type(obj).__name__}")
    if obj.get("v") != PROTOCOL_VERSION:
        raise WireError(f"unsupported protocol version {obj.get('v')!r} (expected {PROTOCOL_VERSION})")
    return obj


def make_request(
    *,
    op: str,
    session: str = "",
    seq: int = 0,
    segment: int = 0,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if op not in VALID_OPS:
        raise WireError(f"unknown op {op!r}")
    return {
        "v": PROTOCOL_VERSION,
        "kind": "req",
        "session": str(session),
        "seq": int(seq),
        "op": op,
        "segment": int(segment),
        "body": {} if body is None else dict(body),
    }


def make_reply(
    *,
    session: str,
    ack: int,
    segment: int,
    ok: bool,
    body: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "v": PROTOCOL_VERSION,
        "kind": "rep",
        "session": str(session),
        "ack": int(ack),
        "segment": int(segment),
        "ok": bool(ok),
        "body": {} if body is None else dict(body),
        "error": error,
    }


def make_event(
    *,
    event: str,
    session: str,
    segment: int,
    body: dict[str, Any],
) -> dict[str, Any]:
    return {
        "v": PROTOCOL_VERSION,
        "kind": "evt",
        "event": str(event),
        "session": str(session),
        "segment": int(segment),
        "body": dict(body),
    }


__all__ = [
    "MAX_LINE_BYTES",
    "PROTOCOL_VERSION",
    "VALID_OPS",
    "WireError",
    "decode_message",
    "encode_message",
    "make_event",
    "make_reply",
    "make_request",
    "sanitize_wire_value",
]
