"""RPC dispatch for MuJoCo workers with the torque-control interface."""

import sys
import traceback
from typing import Any, BinaryIO, Callable

if __package__:
    from ._worker_rpc import STDIN_EOF_MESSAGE, recv_msg, send_msg
else:
    from _worker_rpc import STDIN_EOF_MESSAGE, recv_msg, send_msg


def run_torque_worker(
    stdin: BinaryIO,
    stdout: BinaryIO,
    make_session: Callable[[dict], Any],
    eof_message: str = STDIN_EOF_MESSAGE,
) -> None:
    """Serve torque RPCs using the benchmark-specific session factory."""
    session = None
    try:
        while True:
            try:
                req = recv_msg(stdin, eof_message)
            except EOFError as exc:
                print(f"EOFError: {exc}", file=sys.stderr)
                break
            if req is None:
                break
            op = req.get("op")
            try:
                if op == "init":
                    session = make_session(req)
                    send_msg(stdout, {"ok": True, "result": session.init_metadata()})
                elif op == "step_torque":
                    assert session is not None
                    if req.get("gripper_width_m") is not None and hasattr(session, "set_gripper_width"):
                        session.set_gripper_width(float(req["gripper_width_m"]))
                    send_msg(stdout, {"ok": True, "result": session.step_torque(req["cmd_torque"])})
                elif op == "set_gripper_width":
                    assert session is not None
                    w = session.set_gripper_width(float(req["width_m"]))
                    send_msg(stdout, {"ok": True, "result": {"width_m": w, "snap": session.dynamics_snapshot()}})
                elif op == "render_cameras":
                    assert session is not None
                    resolution = req.get("resolution")
                    kwargs = {"resolution": resolution} if resolution is not None else {}
                    frames, cals = session.render_cameras(tuple(req["names"]), **kwargs)
                    send_msg(stdout, {"ok": True, "result": {"frames": frames, "cals": cals}})
                elif op == "solve_ik":
                    assert session is not None
                    q_out = session.solve_ik(
                        target_pos=req["target_pos"],
                        target_R=req["target_R"],
                        q_init=req["q_init"],
                        q_null=req.get("q_null"),
                        k_null=float(req.get("k_null", 0.0)),
                        null_weights=req.get("null_weights"),
                        iters=int(req.get("iters", 45)),
                    )
                    ik_res: dict[str, Any] = {"q": q_out}
                    ik_st = getattr(session, "_last_ik_status", None)
                    if isinstance(ik_st, dict):
                        ik_res["ik_status"] = dict(ik_st)
                    send_msg(stdout, {"ok": True, "result": ik_res})
                elif op == "compute_fk":
                    assert session is not None
                    pos, quat = session.compute_fk(req["q"])
                    send_msg(stdout, {"ok": True, "result": {"pos": pos, "quat_wxyz": quat}})
                elif op == "close":
                    if session is not None:
                        session.close()
                        session = None
                    send_msg(stdout, {"ok": True, "result": None})
                    break
                else:
                    raise ValueError(f"Unknown RPC op: {op!r}")
            except Exception as exc:
                send_msg(
                    stdout,
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()},
                )
    finally:
        if session is not None:
            session.close()
