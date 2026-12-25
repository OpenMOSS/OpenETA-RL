"""Single-writer stdlib TCP JSON-Lines NUC server decoupled from the supervision loop.

Network I/O never touches the robot directly: a dedicated supervision thread ticks
``RealControlEngine.step_supervision()`` at ~200 Hz, enforces deadman timeouts even if
no packets arrive, and pushes 50 Hz state snapshots + segment results over the socket.
"""

from __future__ import annotations

import argparse
import queue
import secrets
import select
import socket
import ssl
import threading
import time
from typing import Any

from ..wire import (
    MAX_LINE_BYTES,
    WireError,
    decode_message,
    encode_message,
    make_event,
    make_reply,
)
from .engine import EngineError, RealControlEngine


def _compact_sample(sample: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in sample.items() if k != "ee_jacobian"}


def _peak_force_sample_index(samples: list[dict[str, Any]]) -> int | None:
    best_idx: int | None = None
    best_val = -1.0
    for idx, s in enumerate(samples):
        fv = s.get("force_norm_n")
        if fv is None:
            continue
        try:
            f = float(fv)
        except (TypeError, ValueError):
            continue
        if f > best_val:
            best_val = f
            best_idx = idx
    return best_idx


def _fit_result_to_wire(res: dict[str, Any], *, max_bytes: int = 48000) -> dict[str, Any]:
    """Guarantee a segment result or stop reply encodes strictly below MAX_LINE_BYTES."""
    out = dict(res)
    raw_samples = list(out.get("samples") or [])
    compact_samples = [_compact_sample(s) for s in raw_samples]
    out["samples"] = compact_samples
    if isinstance(out.get("state"), dict):
        out["state"] = _compact_sample(out["state"])
    while True:
        try:
            enc = encode_message({"v": 1, "kind": "evt", "event": "result", "session": "0" * 16, "segment": 99999, "body": out})
            if len(enc) <= max_bytes:
                return out
        except WireError:
            pass
        cur = out.get("samples") or []
        if len(cur) <= 2:
            out["samples"] = cur[-1:] if cur else []
            return out
        keep_n = max(2, len(cur) // 2)
        stride = max(1, len(cur) // keep_n)
        indices = set(range(0, len(cur), stride))
        indices.add(0)
        indices.add(len(cur) - 1)
        peak_idx = _peak_force_sample_index(cur)
        if peak_idx is not None:
            indices.add(peak_idx)
        out["samples"] = [cur[i] for i in sorted(indices)]


class NucControlServer:
    """Single-writer TCP JSON-Lines server hosting a :class:`RealControlEngine`."""

    def __init__(
        self,
        engine: RealControlEngine,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        supervision_hz: float = 200.0,
        state_push_hz: float = 50.0,
        ssl_context: ssl.SSLContext | None = None,
        auth_token: str | None = None,
    ) -> None:
        self.engine = engine
        self._host = host
        self._port = int(port)
        self._sup_dt = 1.0 / max(10.0, float(supervision_hz))
        self._push_dt = 1.0 / max(1.0, float(state_push_hz))
        self._ssl_context = ssl_context
        self._auth_token = (auth_token or "").strip() or None

        self._sock: socket.socket | None = None
        self._stop_evt = threading.Event()
        self._engine_lock = threading.RLock()
        self._active_conn_lock = threading.Lock()
        self._active_session: str = ""
        self._last_seq: int = -1
        self._send_queue: queue.Queue[bytes] | None = None
        self._accept_thread: threading.Thread | None = None
        self._sup_thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        if self._sock is None:
            raise RuntimeError("server is not started")
        host, port = self._sock.getsockname()[:2]
        return str(host), int(port)

    def start(self) -> tuple[str, int]:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self._host, self._port))
        srv.listen(4)
        srv.settimeout(0.2)
        self._sock = srv
        self._stop_evt.clear()
        self._sup_thread = threading.Thread(target=self._supervision_loop, name="nuc-supervision", daemon=True)
        self._sup_thread.start()
        self._accept_thread = threading.Thread(target=self._accept_loop, name="nuc-accept", daemon=True)
        self._accept_thread.start()
        return self.address

    def close(self) -> None:
        self._stop_evt.set()
        with self._engine_lock:
            if self.engine.machine_state == "RUNNING":
                self.engine.stop_segment(reason="server_shutdown")
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
        if self._sup_thread is not None:
            self._sup_thread.join(timeout=2.0)

    def _enqueue_send(self, frame: bytes, *, critical: bool = False) -> None:
        q = self._send_queue
        if q is None:
            return
        try:
            q.put_nowait(frame)
            return
        except queue.Full:
            if not critical:
                # Drop stale state pushes if consumer lags; never block supervision loop.
                return
        # Critical result frame: evict oldest stale frames so PC2 never hangs waiting for segment result.
        for _ in range(4):
            try:
                q.get_nowait()
            except queue.Empty:
                break
            try:
                q.put_nowait(frame)
                return
            except queue.Full:
                continue

    def _emit_result_event(self, res: dict[str, Any]) -> None:
        wire_res = _fit_result_to_wire(res)
        evt = make_event(
            event="result",
            session=self._active_session,
            segment=int(res.get("segment", 0)),
            body=wire_res,
        )
        try:
            self._enqueue_send(encode_message(evt), critical=True)
        except WireError:
            wire_res["samples"] = []
            evt = make_event(
                event="result",
                session=self._active_session,
                segment=int(res.get("segment", 0)),
                body=wire_res,
            )
            self._enqueue_send(encode_message(evt), critical=True)

    def _supervision_loop(self) -> None:
        last_push = 0.0
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            try:
                with self._engine_lock:
                    for pending in self.engine.pop_pending_results():
                        self._emit_result_event(pending)
                    res = self.engine.step_supervision()
                    if res is not None:
                        self._emit_result_event(res)
                    eff_push_dt = self._push_dt if self.engine.machine_state == "RUNNING" else max(self._push_dt, 0.05)
                    if t0 - last_push >= eff_push_dt and self._send_queue is not None:
                        st = self.engine.sample_state()
                        seg_id = self.engine._active.segment_id if self.engine._active is not None else 0
                        evt = make_event(
                            event="state",
                            session=self._active_session,
                            segment=seg_id,
                            body=_compact_sample(st),
                        )
                        try:
                            self._enqueue_send(encode_message(evt))
                        except WireError:
                            pass
                        last_push = t0
            except Exception as exc:
                # Supervision must NEVER die silently: stop hardware & latch FAULT!
                with self._engine_lock:
                    try:
                        self.engine._latch_fault(f"supervision_error:{type(exc).__name__}")
                        stop_res = self.engine.stop_segment(reason="supervision_error")
                        self._emit_result_event(stop_res)
                    except Exception:
                        pass
            sleep_s = self._sup_dt - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_evt.is_set():
            try:
                conn, _addr = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            if self._ssl_context is not None:
                try:
                    conn = self._ssl_context.wrap_socket(conn, server_side=True)
                except OSError:
                    conn.close()
                    continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(5.0)
            # Single-writer session: handle connection inline (reject concurrent writers cleanly).
            self._serve_connection(conn)

    def _serve_connection(self, conn: socket.socket) -> None:
        send_q: queue.Queue[bytes] = queue.Queue(maxsize=64)
        conn_closed = threading.Event()
        with self._active_conn_lock:
            self._active_session = secrets.token_hex(8)
            self._last_seq = -1
            self._send_queue = send_q

        def _writer() -> None:
            while not conn_closed.is_set() and not self._stop_evt.is_set():
                try:
                    frame = send_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    conn.sendall(frame)
                except OSError:
                    conn_closed.set()
                    break

        w_thread = threading.Thread(target=_writer, name="nuc-writer", daemon=True)
        w_thread.start()

        buf = bytearray()
        try:
            while not self._stop_evt.is_set() and not conn_closed.is_set():
                rlist, _, _ = select.select([conn], [], [], 0.2)
                if not rlist:
                    continue
                try:
                    chunk = conn.recv(4096)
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
                    reply = self._dispatch_line(raw_line)
                    try:
                        send_q.put(encode_message(reply), timeout=0.2)
                    except queue.Full:
                        conn_closed.set()
                        break
        finally:
            conn_closed.set()
            with self._engine_lock:
                if self.engine.machine_state == "RUNNING":
                    self.engine.stop_segment(reason="connection_closed")
            with self._active_conn_lock:
                self._send_queue = None
            w_thread.join(timeout=1.0)
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch_line(self, raw_line: bytes) -> dict[str, Any]:
        try:
            req = decode_message(raw_line)
        except WireError as exc:
            return make_reply(session=self._active_session, ack=-1, segment=0, ok=False, error=str(exc))

        op = req.get("op")
        seq = int(req.get("seq", -1))
        seg = int(req.get("segment", 0))
        body = req.get("body") if isinstance(req.get("body"), dict) else {}
        sess = str(req.get("session", ""))

        if op == "get_capabilities" and self._auth_token is not None:
            provided = str(body.get("auth_token") or "")
            if not secrets.compare_digest(provided, self._auth_token):
                return make_reply(session="", ack=seq, segment=seg, ok=False, error="authentication failed")
        if op != "get_capabilities":
            if sess != self._active_session:
                return make_reply(session=self._active_session, ack=seq, segment=seg, ok=False, error="session mismatch")
            if seq <= self._last_seq:
                return make_reply(session=self._active_session, ack=seq, segment=seg, ok=False, error=f"stale/duplicate seq {seq} <= {self._last_seq}")
        self._last_seq = max(self._last_seq, seq)

        with self._engine_lock:
            try:
                if op == "get_capabilities":
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=self.engine.get_capabilities())
                if op == "state":
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=self.engine.sample_state())
                if op == "configure":
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=self.engine.configure(body))
                if op == "start":
                    rep = self.engine.start_segment(seg, body)
                    if "immediate_result" in rep and isinstance(rep["immediate_result"], dict):
                        rep["immediate_result"] = _fit_result_to_wire(rep["immediate_result"])
                    elif self.engine._last_state is not None:
                        evt = make_event(
                            event="state",
                            session=self._active_session,
                            segment=seg,
                            body=_compact_sample(self.engine._last_state),
                        )
                        try:
                            self._enqueue_send(encode_message(evt))
                        except WireError:
                            pass
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=rep)
                if op == "renew":
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=self.engine.renew_lease(seg, sample_id=body.get("sample_id")))
                if op == "update":
                    rep = self.engine.update_streaming(seg, body)
                    if isinstance(rep, dict) and isinstance(rep.get("result"), dict):
                        rep = dict(rep, result=_fit_result_to_wire(rep["result"]))
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=rep)
                if op == "stop":
                    res = self.engine.stop_segment(reason=str(body.get("reason") or "requested_stop"))
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=_fit_result_to_wire(res))
                if op == "arm":
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=self.engine.arm())
                if op == "disarm":
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=self.engine.disarm())
                if op == "clear_fault":
                    return make_reply(session=self._active_session, ack=seq, segment=seg, ok=True, body=self.engine.clear_fault(recover_hardware=bool(body.get("recover_hardware", True))))
                return make_reply(session=self._active_session, ack=seq, segment=seg, ok=False, error=f"unknown op {op!r}")
            except (EngineError, RuntimeError, ValueError) as exc:
                return make_reply(session=self._active_session, ack=seq, segment=seg, ok=False, error=str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description="ETA Real-Robot NUC 1 kHz Control Server (franky >= 2.1.0)")
    parser.add_argument("--robot-host", default="172.16.0.3", help="Franka FCI IP address")
    parser.add_argument("--bind", default="127.0.0.1", help="TCP bind host (set to dedicated robot NIC IP, e.g. 172.16.0.2)")
    parser.add_argument("--port", type=int, default=4243, help="TCP bind port")
    parser.add_argument("--tls-cert", default=None, help="Optional PEM server certificate for TLS/mTLS")
    parser.add_argument("--tls-key", default=None, help="Optional PEM server private key for TLS/mTLS")
    parser.add_argument("--tls-ca", default=None, help="Optional PEM CA bundle to require client certificates (mTLS)")
    parser.add_argument("--auth-token", default=None, help="Optional shared secret token required on handshake (or set ETA_NUC_TOKEN)")
    parser.add_argument("--disarmed", action="store_true", help="Start engine in DISARMED state requiring explicit arm RPC")
    parser.add_argument("--gripper", default="robotiq_2f85", choices=("robotiq_2f85", "franka_hand", "none"))
    parser.add_argument("--gripper-port", default="/dev/ttyUSB0")
    parser.add_argument("--ft-port", default=None, help="Optional Robotiq FT-300 serial port for keepalive monitoring")
    parser.add_argument("--load-mass-kg", type=float, default=None)
    parser.add_argument("--load-com", type=float, nargs=3, default=None)
    parser.add_argument("--workspace-min", type=float, nargs=3, default=None)
    parser.add_argument("--workspace-max", type=float, nargs=3, default=None)
    parser.add_argument("--q-home", type=float, nargs=7, default=None)
    parser.add_argument("--gripper-geometry-json", default=None)
    parser.add_argument("--default-mode", default="joint_traj")
    parser.add_argument("--disable-modes", nargs="*", default=(), help="Controller modes to omit from capabilities/MCP")
    parser.add_argument("--ignore-realtime", action="store_true", help="Allow running without PREEMPT_RT (e.g. franky-sim)")
    args = parser.parse_args()

    import copy
    import json
    import os
    from pathlib import Path
    from .fr3 import FR3_DEFAULT_LIMITS, FR3Config, FR3HardwareAdapter

    ssl_ctx: ssl.SSLContext | None = None
    if args.tls_cert or args.tls_key:
        if not (args.tls_cert and args.tls_key):
            raise SystemExit("Both --tls-cert and --tls-key must be provided to enable TLS")
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(certfile=args.tls_cert, keyfile=args.tls_key)
        if args.tls_ca:
            ssl_ctx.load_verify_locations(cafile=args.tls_ca)
            ssl_ctx.verify_mode = ssl.CERT_REQUIRED
    auth_token = args.auth_token or os.environ.get("ETA_NUC_TOKEN") or None

    limits = copy.deepcopy(FR3_DEFAULT_LIMITS)
    if args.workspace_min is not None:
        limits["safety"]["workspace_min_m"] = [float(v) for v in args.workspace_min]
    if args.workspace_max is not None:
        limits["safety"]["workspace_max_m"] = [float(v) for v in args.workspace_max]
    g_geo = (
        json.loads(Path(args.gripper_geometry_json).read_text(encoding="utf-8"))
        if args.gripper_geometry_json
        else None
    )

    cfg = FR3Config(
        host=args.robot_host,
        enforce_realtime=not args.ignore_realtime,
        load_mass_kg=args.load_mass_kg,
        load_com_f_m=tuple(args.load_com) if args.load_com is not None else None,
        gripper_kind=args.gripper,
        gripper_port=args.gripper_port,
        ft_port=args.ft_port,
        default_mode=args.default_mode,
        disabled_modes=tuple(args.disable_modes),
        gripper_geometry=g_geo,
        q_home_rad=tuple(args.q_home) if args.q_home is not None else None,
        limits=limits,
    )
    adapter = FR3HardwareAdapter(cfg)
    adapter.connect()
    engine = RealControlEngine(adapter, armed=not args.disarmed)
    srv = NucControlServer(engine, host=args.bind, port=args.port, ssl_context=ssl_ctx, auth_token=auth_token)
    addr = srv.start()
    print(f"[ETA-NUC] Listening on tcp://{addr[0]}:{addr[1]} (FR3={args.robot_host}, franky={adapter._franky_version})", flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[ETA-NUC] Shutting down gracefully...", flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    main()
