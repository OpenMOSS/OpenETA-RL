"""Isolated compute-only worker subprocess for model-authored closed-loop policies.

Protocol (newline-delimited JSON on stdin/stdout):
  1. Load request:
     {"code": "<python source>", "robot_mjcf": "<optional path>",
      "action_space": "torque"|"joint_target", "dof": 7, "dual_arm": false, "side_dof": null}
     Load reply:
     {"ok": true} or {"ok": false, "kind": "model"|"infra", "error": "..."}
  2. Step / dry-run request:
     {"op": "step"|"dry_run", "obs": {...}, "goal": {...}}
     Reply:
     {"ok": true, "action": {...}, "torque": [...] (when torque action present)}
     or {"ok": false, "kind": "model"|"infra", "error": "..."}

The worker has NO simulator handle, NO privileged obstacle/marker state, and NO verifier.
It may import standard scientific libraries (math, numpy, scipy, mujoco for robot-only FK/J),
``robot_sdk/control_math.py``, and read-only workspace helper modules.
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
from typing import Any

import numpy as np

_MAX_POLICY_INFO_BYTES = 2048
_ALLOWED_BOUNDED_REF_KEYS = frozenset(
    (
        "pos",
        "quat_wxyz",
        "euler_xyz",
        "q_target",
        "left_q",
        "q_left",
        "right_q",
        "q_right",
        "left_pos",
        "left_quat_wxyz",
        "right_pos",
        "right_quat_wxyz",
        "gains",
        "wrench_ff",
        "force_target_n",
        "gripper",
        "gripper_left",
        "gripper_right",
        "stop",
        "reason",
        "info",
    )
)
_ALLOWED_GAIN_KEYS = frozenset(("kp_pos", "kp_ori", "damping", "kp_joint", "kd_joint"))
_ALLOWED_DRIVE_FIELDS = frozenset(("stiffness", "damping", "force_limit"))
_MIN_GRIPPER_SLEW_STEP = 0.001
_MAX_GRIPPER_SLEW_STEP = 0.2
_ALLOWED_TORQUE_KEYS = frozenset(("torque", "gripper", "stop", "brake", "reason", "info"))
_ALLOWED_JOINT_KEYS = frozenset(
    (
        "q_target",
        "left_q",
        "q_left",
        "right_q",
        "q_right",
        "left_pos",
        "left_quat_wxyz",
        "right_pos",
        "right_quat_wxyz",
        "gripper",
        "gripper_left",
        "gripper_right",
        "left_arm_drive",
        "right_arm_drive",
        "left_gripper_drive",
        "right_gripper_drive",
        "gripper_slew_step",
        "stop",
        "brake",
        "reason",
        "info",
    )
)


def _sanitize(text: str, limit: int = 300) -> str:
    cleaned = " ".join(str(text).splitlines())
    return cleaned[:limit]


def _controller_error(exc: Exception) -> str:
    line = exc.lineno if isinstance(exc, SyntaxError) and exc.filename == "<custom_controller>" else None
    for frame, lineno in traceback.walk_tb(exc.__traceback__):
        if frame.f_code.co_filename == "<custom_controller>":
            line = lineno
    # Exclude __notes__ and stack frames; preserve user exception type + message for debugging.
    exc_lines = traceback.format_exception_only(type(exc), exc)
    notes = getattr(exc, "__notes__", None) or []
    core = exc_lines[: len(exc_lines) - len(notes)] or exc_lines
    tail = ("".join(core).splitlines() or [type(exc).__name__])[-1]
    return f"<custom_controller> line {line}: {tail}" if line else tail


def _parse_vec(val: Any, expected_len: int, name: str) -> list[float]:
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    if arr.size != expected_len:
        raise ValueError(f"{name} must have {expected_len} numbers, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} returned NaN or Inf")
    return [float(v) for v in arr]


def _parse_gripper(val: Any, name: str) -> float | str | None:
    if val is None:
        return None
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("open", "close"):
            return low
        raise ValueError(f"{name} string must be 'open' or 'close', got {val!r}")
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be 'open', 'close', or a finite float in meters")
    fv = float(val)
    if not math.isfinite(fv) or not (0.0 <= fv <= 0.15):
        raise ValueError(f"{name} numeric width must be in [0.0, 0.15] m, got {val}")
    return fv


def _parse_drive_scalar(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite non-negative float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {val}")
    return fv


def _parse_drive_dict(
    val: Any,
    name: str,
    *,
    allow_vec_len: int | None,
) -> dict[str, float | list[float]]:
    if not isinstance(val, dict):
        raise ValueError(f"{name} must be a dict, got {type(val).__name__}")
    unknown = set(val.keys()) - _ALLOWED_DRIVE_FIELDS
    if unknown:
        raise ValueError(
            f"unknown key(s) {sorted(unknown)} in {name}; allowed={sorted(_ALLOWED_DRIVE_FIELDS)}"
        )
    parsed: dict[str, float | list[float]] = {}
    for field, fval in val.items():
        fname = f"{name}[{field!r}]"
        if allow_vec_len is not None and isinstance(fval, (list, tuple, np.ndarray)):
            if isinstance(fval, np.ndarray):
                if fval.dtype == np.bool_ or fval.ndim != 1:
                    raise ValueError(
                        f"{fname} must be a 1D list of {allow_vec_len} finite non-negative floats"
                    )
                items = fval.tolist()
            else:
                items = list(fval)
            if len(items) != allow_vec_len:
                raise ValueError(f"{fname} must have {allow_vec_len} numbers, got {len(items)}")
            parsed[field] = [_parse_drive_scalar(x, f"{fname}[{i}]") for i, x in enumerate(items)]
        else:
            parsed[field] = _parse_drive_scalar(fval, fname)
    return parsed


def _parse_gripper_slew_step(val: Any) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"gripper_slew_step must be a finite float in [{_MIN_GRIPPER_SLEW_STEP}, {_MAX_GRIPPER_SLEW_STEP}]"
        )
    fv = float(val)
    if not math.isfinite(fv) or not (_MIN_GRIPPER_SLEW_STEP <= fv <= _MAX_GRIPPER_SLEW_STEP):
        raise ValueError(
            f"gripper_slew_step must be in [{_MIN_GRIPPER_SLEW_STEP}, {_MAX_GRIPPER_SLEW_STEP}], got {val}"
        )
    return fv


def _json_clean(val: Any, _depth: int = 0) -> Any:
    if _depth > 6:
        return _sanitize(val, 80)
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        return None if not math.isfinite(val) else (0.0 if val == 0.0 else val)
    if isinstance(val, np.ndarray):
        return _json_clean(val.tolist(), _depth + 1)
    if isinstance(val, np.generic):
        return _json_clean(val.item(), _depth + 1)
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return {str(k): _json_clean(v, _depth + 1) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_clean(v, _depth + 1) for v in val]
    return _sanitize(val, 120)


def _parse_info(val: Any) -> dict[str, Any] | None:
    if val is None:
        return None
    if not isinstance(val, dict):
        raise ValueError(f"action['info'] must be a dict, got {type(val).__name__}")
    cleaned = _json_clean(val)
    encoded = json.dumps(cleaned, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) <= _MAX_POLICY_INFO_BYTES:
        return cleaned
    bounded: dict[str, Any] = {"_truncated": True}
    for k, v in cleaned.items():
        if k == "_truncated":
            continue
        cand = {**bounded, k: v}
        if len(json.dumps(cand, separators=(",", ":"), allow_nan=False).encode("utf-8")) <= _MAX_POLICY_INFO_BYTES:
            bounded = cand
        elif isinstance(v, str):
            # Preserve prefix of an oversized string entry when space remains.
            budget = _MAX_POLICY_INFO_BYTES - len(
                json.dumps({**bounded, k: ""}, separators=(",", ":"), allow_nan=False).encode("utf-8")
            )
            if budget > 16:
                bounded[k] = v[: budget - 8] + "..."
    return bounded


def _load_policy(
    code: str,
    robot_mjcf: str | None = None,
    *,
    workspace_dir: str | None = None,
    robot_spec: str | None = None,
    robot_urdf: str | None = None,
    action_space: str = "torque",
) -> Any:
    namespace: dict[str, Any] = {
        "__name__": "custom_controller",
        "WORKSPACE_DIR": workspace_dir,
        "ROBOT_SPEC_PATH": robot_spec,
        "ROBOT_URDF_PATH": robot_urdf,
        "ROBOT_MJCF_PATH": robot_mjcf,
    }
    exec(compile(code, "<custom_controller>", "exec"), namespace)
    if action_space == "bounded_reference":
        fn = namespace.get("compute_action")
        if not callable(fn):
            raise ValueError(
                "Custom controller on bounded_reference backend must define callable `compute_action(obs, goal)` "
                "returning a dict (legacy `compute_torque` is not allowed here)."
            )
        return fn
    fn = namespace.get("compute_action") or namespace.get("compute_torque") or namespace.get("policy")
    if not callable(fn):
        raise ValueError(
            "Custom controller must define callable `compute_action(obs, goal)` "
            "(or legacy `compute_torque(obs, goal)` / `policy(obs, goal)`)."
        )
    return fn


def _normalize_action(
    raw: Any,
    *,
    action_space: str,
    dof: int,
    dual_arm: bool,
    side_dof: int | None,
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        if action_space == "bounded_reference":
            raise ValueError(
                "compute_action on bounded_reference backend must return a dict "
                "(e.g. {'pos': ...}, {'q_target': ...}, or {'stop': True}), not a bare vector"
            )
        if action_space == "torque":
            vec = _parse_vec(raw, dof, "compute_torque")
            return {"torque": vec, "stop": False}
        vec = _parse_vec(raw, dof, "q_target")
        return {"q_target": vec, "stop": False}

    if action_space == "bounded_reference":
        unknown = set(raw.keys()) - _ALLOWED_BOUNDED_REF_KEYS
        if unknown:
            raise ValueError(
                f"unknown action key(s) {sorted(unknown)} for action_space='bounded_reference'; "
                f"allowed={sorted(_ALLOWED_BOUNDED_REF_KEYS)}"
            )
    else:
        allowed = _ALLOWED_TORQUE_KEYS if action_space == "torque" else _ALLOWED_JOINT_KEYS
        unknown = set(raw.keys()) - allowed
        if unknown:
            raise ValueError(
                f"unknown action key(s) {sorted(unknown)} for action_space={action_space!r}; "
                f"allowed={sorted(allowed)}"
            )

    stop_raw = raw.get("stop", False)
    if not isinstance(stop_raw, bool):
        raise ValueError(f"action['stop'] must be bool, got {type(stop_raw).__name__}")
    stop = bool(stop_raw)
    brake_raw = raw.get("brake", False)
    if not isinstance(brake_raw, bool):
        raise ValueError(f"action['brake'] must be bool, got {type(brake_raw).__name__}")
    reason = _sanitize(raw["reason"], 120) if raw.get("reason") is not None else None
    info = _parse_info(raw.get("info"))
    out: dict[str, Any] = {"stop": stop}
    if brake_raw:
        out["brake"] = True
    if reason is not None:
        out["reason"] = reason
    if info is not None:
        out["info"] = info

    if action_space == "torque":
        if "gripper" in raw and raw["gripper"] is not None:
            out["gripper"] = _parse_gripper(raw["gripper"], "gripper")
        if "torque" in raw and raw["torque"] is not None:
            out["torque"] = _parse_vec(raw["torque"], dof, "torque")
        elif not stop:
            raise ValueError(
                f"compute_action on torque backend must return 'torque' ({dof} numbers) or stop=True"
            )
        return out

    if action_space == "bounded_reference":
        if stop:
            for g_key in ("gripper", "gripper_left", "gripper_right"):
                if raw.get(g_key) is not None:
                    out[g_key] = _parse_gripper(raw[g_key], g_key)
            return out
        if raw.get("pos") is not None:
            out["pos"] = _parse_vec(raw["pos"], 3, "pos")
        if raw.get("quat_wxyz") is not None:
            out["quat_wxyz"] = _parse_vec(raw["quat_wxyz"], 4, "quat_wxyz")
        elif raw.get("euler_xyz") is not None:
            rpy = _parse_vec(raw["euler_xyz"], 3, "euler_xyz")
            cr, sr = math.cos(0.5 * rpy[0]), math.sin(0.5 * rpy[0])
            cp, sp = math.cos(0.5 * rpy[1]), math.sin(0.5 * rpy[1])
            cy, sy = math.cos(0.5 * rpy[2]), math.sin(0.5 * rpy[2])
            q = [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ]
            qn = math.sqrt(sum(c * c for c in q)) or 1.0
            out["quat_wxyz"] = [c / qn for c in q]
        if raw.get("q_target") is not None:
            out["q_target"] = _parse_vec(raw["q_target"], dof, "q_target")
        eff_side_dof = int(side_dof) if side_dof is not None else (dof // 2 if dual_arm else dof)
        left_q_raw = raw["left_q"] if raw.get("left_q") is not None else raw.get("q_left")
        right_q_raw = raw["right_q"] if raw.get("right_q") is not None else raw.get("q_right")
        if left_q_raw is not None:
            out["q_left"] = _parse_vec(left_q_raw, eff_side_dof, "q_left")
        if right_q_raw is not None:
            out["q_right"] = _parse_vec(right_q_raw, eff_side_dof, "q_right")
        for side in ("left", "right"):
            if raw.get(f"{side}_pos") is not None:
                out[f"{side}_pos"] = _parse_vec(raw[f"{side}_pos"], 3, f"{side}_pos")
            if raw.get(f"{side}_quat_wxyz") is not None:
                out[f"{side}_quat_wxyz"] = _parse_vec(raw[f"{side}_quat_wxyz"], 4, f"{side}_quat_wxyz")
        if raw.get("gains") is not None:
            g = raw["gains"]
            if not isinstance(g, dict):
                raise ValueError("action['gains'] must be a dict")
            bad_g = set(g.keys()) - _ALLOWED_GAIN_KEYS
            if bad_g:
                raise ValueError(f"unknown gains key(s) {sorted(bad_g)}; allowed={sorted(_ALLOWED_GAIN_KEYS)}")
            parsed_g: dict[str, list[float]] = {}
            expected_g = {"kp_pos": 3, "kp_ori": 3, "damping": 6, "kp_joint": dof, "kd_joint": dof}
            for gk, gv in g.items():
                if gv is not None:
                    parsed_g[gk] = _parse_vec(gv, expected_g[gk], f"gains.{gk}")
            if parsed_g:
                out["gains"] = parsed_g
        if raw.get("wrench_ff") is not None:
            out["wrench_ff"] = _parse_vec(raw["wrench_ff"], 6, "wrench_ff")
        if raw.get("force_target_n") is not None:
            ft = float(raw["force_target_n"])
            if not math.isfinite(ft) or ft < 0.0:
                raise ValueError(f"force_target_n must be non-negative finite, got {ft}")
            out["force_target_n"] = ft
        for g_key in ("gripper", "gripper_left", "gripper_right"):
            if raw.get(g_key) is not None:
                out[g_key] = _parse_gripper(raw[g_key], g_key)
        return out

    # Joint-target / dual-arm action space (e.g. RoboTwin SAPIEN).
    _drive_action_keys = (
        "left_arm_drive",
        "right_arm_drive",
        "left_gripper_drive",
        "right_gripper_drive",
        "gripper_slew_step",
    )
    if stop:
        if any(raw.get(k) is not None for k in _drive_action_keys):
            raise ValueError(
                "drive/slew overrides are only supported on advancing physics steps, not stop=True"
            )
        for g_key in ("gripper", "gripper_left", "gripper_right"):
            if raw.get(g_key) is not None:
                out[g_key] = _parse_gripper(raw[g_key], g_key)
        return out

    eff_side_dof = int(side_dof) if side_dof is not None else (dof // 2 if dual_arm else dof)
    for d_key in ("left_arm_drive", "right_arm_drive"):
        if raw.get(d_key) is not None:
            out[d_key] = _parse_drive_dict(raw[d_key], d_key, allow_vec_len=eff_side_dof)
    for d_key in ("left_gripper_drive", "right_gripper_drive"):
        if raw.get(d_key) is not None:
            out[d_key] = _parse_drive_dict(raw[d_key], d_key, allow_vec_len=None)
    if raw.get("gripper_slew_step") is not None:
        out["gripper_slew_step"] = _parse_gripper_slew_step(raw["gripper_slew_step"])

    if "left_q" in raw and raw["left_q"] is not None and "q_left" in raw and raw["q_left"] is not None:
        raise ValueError("specify only one of 'left_q' or 'q_left'")
    if "right_q" in raw and raw["right_q"] is not None and "q_right" in raw and raw["q_right"] is not None:
        raise ValueError("specify only one of 'right_q' or 'q_right'")

    left_q_raw = raw["left_q"] if raw.get("left_q") is not None else raw.get("q_left")
    right_q_raw = raw["right_q"] if raw.get("right_q") is not None else raw.get("q_right")
    if raw.get("q_target") is not None and (left_q_raw is not None or right_q_raw is not None):
        raise ValueError("specify either 'q_target' or 'left_q'/'right_q', not both")

    has_control = False
    if raw.get("q_target") is not None:
        if raw.get("left_pos") is not None or raw.get("right_pos") is not None:
            raise ValueError("cannot combine full 'q_target' with 'left_pos'/'right_pos'; use per-arm 'left_q'/'right_q'")
        out["q_target"] = _parse_vec(raw["q_target"], dof, "q_target")
        has_control = True
    if left_q_raw is not None:
        if raw.get("left_pos") is not None:
            raise ValueError("cannot combine 'left_q' and 'left_pos' on the same arm")
        out["q_left"] = _parse_vec(left_q_raw, eff_side_dof, "left_q")
        has_control = True
    if right_q_raw is not None:
        if raw.get("right_pos") is not None:
            raise ValueError("cannot combine 'right_q' and 'right_pos' on the same arm")
        out["q_right"] = _parse_vec(right_q_raw, eff_side_dof, "right_q")
        has_control = True
    for side in ("left", "right"):
        if raw.get(f"{side}_quat_wxyz") is not None and raw.get(f"{side}_pos") is None:
            raise ValueError(f"'{side}_quat_wxyz' requires '{side}_pos'")
        if raw.get(f"{side}_pos") is not None:
            out[f"{side}_pos"] = _parse_vec(raw[f"{side}_pos"], 3, f"{side}_pos")
            has_control = True
        if raw.get(f"{side}_quat_wxyz") is not None:
            out[f"{side}_quat_wxyz"] = _parse_vec(raw[f"{side}_quat_wxyz"], 4, f"{side}_quat_wxyz")
            has_control = True
    for g_key in ("gripper", "gripper_left", "gripper_right"):
        if raw.get(g_key) is not None:
            out[g_key] = _parse_gripper(raw[g_key], g_key)
            has_control = True

    if not has_control:
        raise ValueError(
            "compute_action on joint-target backend must return at least one joint/pose/gripper target or stop=True"
        )
    return out


class _MissingGoalKey(KeyError):
    """A policy needs a goal field supplied only at execution time."""


class _DryRunGoal(dict):
    def __missing__(self, key):
        raise _MissingGoalKey(key)


def main() -> None:
    # Redirect stray print() calls inside user code away from stdout JSON protocol.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    def send(payload: dict[str, Any]) -> None:
        real_stdout.write(json.dumps(payload) + "\n")
        real_stdout.flush()

    load_line = sys.stdin.readline()
    if not load_line:
        return
    try:
        load_req = json.loads(load_line)
        code = load_req["code"]
        workspace_dir = load_req.get("workspace_dir")
        robot_spec = load_req.get("robot_spec")
        robot_urdf = load_req.get("robot_urdf")
        robot_mjcf = load_req.get("robot_mjcf")
        extra_sys_path = load_req.get("extra_sys_path") or ()
        action_space = str(load_req.get("action_space") or "torque")
        dof = int(load_req.get("dof") or 7)
        dual_arm = bool(load_req.get("dual_arm", False))
        side_dof = int(load_req["side_dof"]) if load_req.get("side_dof") is not None else None
    except Exception as exc:
        send({"ok": False, "kind": "infra", "error": f"bad load request: {type(exc).__name__}"})
        return

    for p in reversed(list(extra_sys_path)):
        if isinstance(p, str) and p and p not in sys.path:
            sys.path.insert(0, p)

    if robot_spec:
        os.environ["ETA_ROBOT_SPEC_PATH"] = str(robot_spec)
    try:
        fn = _load_policy(
            code,
            robot_mjcf,
            workspace_dir=workspace_dir,
            robot_spec=robot_spec,
            robot_urdf=robot_urdf,
            action_space=action_space,
        )
    except Exception as exc:
        send({"ok": False, "kind": "model", "error": _sanitize(f"load failed: {_controller_error(exc)}")})
        return

    send({"ok": True})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            obs = req["obs"]
            goal = req.get("goal") or {}
        except Exception as exc:
            send({"ok": False, "kind": "infra", "error": f"bad step request: {type(exc).__name__}"})
            return

        try:
            raw = fn(obs, _DryRunGoal(goal) if req.get("op") == "dry_run" else goal)
            action = _normalize_action(
                raw,
                action_space=action_space,
                dof=dof,
                dual_arm=dual_arm,
                side_dof=side_dof,
            )
            reply: dict[str, Any] = {"ok": True, "action": action}
            if "torque" in action:
                reply["torque"] = action["torque"]
            send(reply)
        except _MissingGoalKey:
            send({"ok": True, "action": {}})
        except Exception as exc:
            send({"ok": False, "kind": "model", "error": _sanitize(f"runtime error: {_controller_error(exc)}")})


if __name__ == "__main__":
    main()
