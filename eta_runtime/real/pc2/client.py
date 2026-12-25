"""PC2 TCP JSON-Lines client talking to the NUC 1 kHz control server."""

from __future__ import annotations

import os
import queue
import socket
import ssl
import threading
from typing import Any

from ..wire import MAX_LINE_BYTES, WireError, decode_message, encode_message, make_request


class NucClientError(RuntimeError):
    """Raised when a NUC RPC fails, times out, or drops connection."""


class NucControlClient:
    """Thread-safe single-connection client for :class:`NucControlServer`."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4243,
        *,
        connect_timeout_s: float = 5.0,
        ssl_context: ssl.SSLContext | None = None,
        auth_token: str | None = None,
    ) -> None:
        self._host = host
        self._port = int(port)
        self._connect_timeout_s = float(connect_timeout_s)
        self._ssl_context = ssl_context
        tok = auth_token if auth_token is not None else os.environ.get("ETA_NUC_TOKEN")
        self._auth_token = (tok or "").strip() or None

        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._rx_thread: threading.Thread | None = None

        self._session: str = ""
        self._seq: int = 0
        self._pending_replies: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._segment_results: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._latest_state: dict[str, Any] | None = None

    def connect(self) -> dict[str, Any]:
        raw = socket.create_connection((self._host, self._port), timeout=self._connect_timeout_s)
        if self._ssl_context is not None:
            raw = self._ssl_context.wrap_socket(raw, server_hostname=self._host)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        raw.settimeout(0.2)
        self._sock = raw
        self._stop_evt.clear()
        self._rx_thread = threading.Thread(target=self._rx_loop, name="pc2-nuc-rx", daemon=True)
        self._rx_thread.start()
        return self.get_capabilities()

    def close(self) -> None:
        self._stop_evt.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=2.0)

    @property
    def latest_state(self) -> dict[str, Any] | None:
        with self._state_lock:
            return dict(self._latest_state) if self._latest_state is not None else None

    def _rx_loop(self) -> None:
        assert self._sock is not None
        buf = bytearray()
        while not self._stop_evt.is_set():
            try:
                chunk = self._sock.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > MAX_LINE_BYTES * 2:
                break
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                raw_line = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                try:
                    msg = decode_message(raw_line)
                except WireError:
                    continue
                kind = msg.get("kind")
                if kind == "rep":
                    ack = int(msg.get("ack", -1))
                    if msg.get("session"):
                        self._session = str(msg["session"])
                    with self._state_lock:
                        q = self._pending_replies.get(ack)
                    if q is not None:
                        q.put(msg)
                elif kind == "evt":
                    evt = msg.get("event")
                    body = msg.get("body") if isinstance(msg.get("body"), dict) else {}
                    if evt == "state":
                        with self._state_lock:
                            self._latest_state = body
                    elif evt == "result":
                        seg = int(msg.get("segment", body.get("segment", 0)))
                        with self._state_lock:
                            rq = self._segment_results.setdefault(seg, queue.Queue(maxsize=4))
                        try:
                            rq.put_nowait(body)
                        except queue.Full:
                            pass

    def _rpc(self, op: str, *, segment: int = 0, body: dict[str, Any] | None = None, timeout_s: float = 5.0) -> dict[str, Any]:
        if self._sock is None:
            raise NucClientError("NUC client is not connected")
        with self._send_lock:
            self._seq += 1
            seq = self._seq
            rq: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
            with self._state_lock:
                self._pending_replies[seq] = rq
            frame = encode_message(
                make_request(op=op, session=self._session, seq=seq, segment=segment, body=body)
            )
            try:
                self._sock.sendall(frame)
            except OSError as exc:
                with self._state_lock:
                    self._pending_replies.pop(seq, None)
                raise NucClientError(f"send failed for {op}: {exc}") from exc
        try:
            rep = rq.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise NucClientError(f"timeout waiting for NUC reply to {op} (seq={seq})") from exc
        finally:
            with self._state_lock:
                self._pending_replies.pop(seq, None)
        if not rep.get("ok"):
            raise NucClientError(str(rep.get("error") or f"NUC rejected {op}"))
        return dict(rep.get("body") or {})

    def get_capabilities(self) -> dict[str, Any]:
        body = {"auth_token": self._auth_token} if self._auth_token is not None else None
        return self._rpc("get_capabilities", body=body)

    def state(self) -> dict[str, Any]:
        st = self._rpc("state")
        with self._state_lock:
            self._latest_state = st
        return st

    def configure(self, params: dict[str, Any]) -> dict[str, Any]:
        return self._rpc("configure", body=params)

    def start(self, segment: int, body: dict[str, Any]) -> dict[str, Any]:
        with self._state_lock:
            self._segment_results.setdefault(int(segment), queue.Queue(maxsize=4))
        return self._rpc("start", segment=segment, body=body)

    def renew(self, segment: int, *, sample_id: int | None = None) -> dict[str, Any]:
        return self._rpc("renew", segment=segment, body={"sample_id": sample_id} if sample_id is not None else {})

    def update(self, segment: int, action: dict[str, Any], *, sample_id: int | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"action": action}
        if sample_id is not None:
            body["sample_id"] = sample_id
        return self._rpc("update", segment=segment, body=body)

    def stop(self, segment: int = 0, *, reason: str = "requested_stop") -> dict[str, Any]:
        return self._rpc("stop", segment=segment, body={"reason": reason}, timeout_s=10.0)

    def arm(self) -> dict[str, Any]:
        return self._rpc("arm")

    def disarm(self) -> dict[str, Any]:
        return self._rpc("disarm")

    def clear_fault(self, *, recover_hardware: bool = True) -> dict[str, Any]:
        return self._rpc("clear_fault", body={"recover_hardware": bool(recover_hardware)})

    def pop_segment_result(self, segment: int, *, timeout_s: float = 0.05) -> dict[str, Any] | None:
        with self._state_lock:
            rq = self._segment_results.setdefault(int(segment), queue.Queue(maxsize=4))
        try:
            res = rq.get(timeout=timeout_s)
        except queue.Empty:
            return None
        with self._state_lock:
            self._segment_results.pop(int(segment), None)
        return res


__all__ = ["NucClientError", "NucControlClient"]
