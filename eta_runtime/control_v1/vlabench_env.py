"""Stage 2 VLABench world-knowledge semantic Panda adapter & isolated worker for control_v1.

Bridges OpenMOSS VLABench MuJoCo/dm_control primitive & composite tasks behind the
unified 100 Hz direct-torque + wrist F/T + calibrated RGB-D ``observe(point_queries=...)``
+ robot-only workspace interface of ``control_v1``.

Runs the simulator inside an isolated subprocess (``ETA_VLABENCH_PYTHON``, CPU OSMesa)
using this module's ``--worker`` entry point so no separate worker file is needed.
"""

from __future__ import annotations

import copy
import inspect
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# Canonical upstream OpenMOSS/VLABench registered task aliases.
_VLABENCH_UPSTREAM_TASK_ALIASES: dict[str, str] = {
    "rearrange_book": "book_rearrange",
    "serve_tea": "get_coffee",
    "hang_picture": "hang_picture_on_specific_nail",
    "play_texas_holdem": "texas_holdem",
}

VLABENCH_OFFICIAL_TRACKS: tuple[str, ...] = (
    "track_1_in_distribution",
    "track_2_cross_category",
    "track_3_common_sense",
    "track_4_semantic_instruction",
    "track_6_unseen_texture",
)

VLABENCH_OFFICIAL_COMPLEX_TASKS: tuple[str, ...] = (
    "cook_dishes",
    "book_rearrange",
    "texas_holdem",
    "cool_drink",
    "make_juice",
    "hammer_nail_and_hang_picture",
    "take_chemistry_experiment",
)


# ---------------------------------------------------------------------------
# Standalone subprocess worker (--worker, runs inside ETA_VLABENCH_PYTHON)
# ---------------------------------------------------------------------------


def _vlabench_worker_main() -> None:
    """Isolated VLABench MuJoCo/dm_control worker RPC loop on binary fd 1."""
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    if __package__:
        from ._mujoco_ik import GRIPPER_MAX_WIDTH_M, _MujocoTorqueSession, _read_arm_torque_limits
        from ._torque_worker import run_torque_worker
        from ._worker_rpc import extract_task_checker_source
        from .control_math import UNLIMITED_JOINT_PLAN_BOUND_RAD
    else:
        from _mujoco_ik import GRIPPER_MAX_WIDTH_M, _MujocoTorqueSession, _read_arm_torque_limits
        from _torque_worker import run_torque_worker
        from _worker_rpc import extract_task_checker_source
        from control_math import UNLIMITED_JOINT_PLAN_BOUND_RAD

    import mujoco
    import numpy as np

    default_torque_limits = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0], dtype=np.float64)
    _base_configs: dict[str, Any] = {}
    _track_cache: dict[str, dict[str, Any]] = {}

    class _VLABenchSimSession(_MujocoTorqueSession):
        def __init__(
            self,
            *,
            task_name: str,
            seed: int,
            render_offscreen: bool,
            image_width: int,
            image_height: int,
            camera_names: tuple[str, ...] | None,
            suite: str | None = None,
        ) -> None:
            self.task_name = task_name
            self.upstream_task_name = _VLABENCH_UPSTREAM_TASK_ALIASES.get(task_name.strip().lower(), task_name)
            self.suite = str(suite).strip().lower() if suite else None
            self.seed = int(seed)
            self.render_offscreen = bool(render_offscreen)
            self.image_width = int(image_width)
            self.image_height = int(image_height)

            import json
            import random

            import VLABench  # type: ignore[import-untyped]
            import VLABench.envs as vla_envs  # type: ignore[import-untyped]
            import VLABench.robots  # type: ignore[import-untyped]  # noqa: F401
            import VLABench.tasks  # type: ignore[import-untyped]  # noqa: F401
            from VLABench.envs import load_env  # type: ignore[import-untyped]

            if not _base_configs and hasattr(vla_envs, "TASK_CONFIG") and hasattr(vla_envs, "ROBOT_CONFIG"):
                _base_configs["task"] = copy.deepcopy(vla_envs.TASK_CONFIG)
                _base_configs["robot"] = copy.deepcopy(vla_envs.ROBOT_CONFIG)

            episode_cfg: dict[str, Any] | None = None
            if self.suite in VLABENCH_OFFICIAL_TRACKS:
                if self.suite not in _track_cache:
                    track_path = (
                        Path(VLABench.__file__).resolve().parent
                        / "configs"
                        / "evaluation"
                        / "tracks"
                        / f"{self.suite}.json"
                    )
                    if not track_path.is_file():
                        raise FileNotFoundError(f"Official VLABench track JSON not found: {track_path}")
                    _track_cache[self.suite] = json.loads(track_path.read_text(encoding="utf-8"))
                track_data = _track_cache[self.suite]
                eps = track_data.get(self.upstream_task_name)
                if not isinstance(eps, list) or not eps:
                    raise ValueError(
                        f"Task {self.upstream_task_name!r} not found in official VLABench track {self.suite!r}"
                    )
                if not (0 <= self.seed < len(eps)):
                    raise ValueError(
                        f"Episode index seed={self.seed} out of range [0, {len(eps) - 1}] for "
                        f"{self.suite}:{self.upstream_task_name}"
                    )
                episode_cfg = eps[self.seed]

            last_exc: Exception | None = None
            self._env = None
            max_retries = 3 if episode_cfg is not None else 5
            for retry in range(max_retries):
                eff_seed = self.seed + retry * 997
                random.seed(eff_seed)
                np.random.seed(eff_seed)
                try:
                    import torch  # type: ignore[import-untyped]

                    torch.manual_seed(eff_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(eff_seed)
                except Exception:
                    pass
                if _base_configs:
                    vla_envs.TASK_CONFIG = copy.deepcopy(_base_configs["task"])
                    # Upstream load_env indexes default_config["task"] unconditionally even when a task's
                    # series config omits "task" (e.g. hang_picture, play_texas_holdem in a fresh worker).
                    vla_envs.TASK_CONFIG.setdefault("default", {}).setdefault("task", {})
                    vla_envs.ROBOT_CONFIG = copy.deepcopy(_base_configs["robot"])
                try:
                    if episode_cfg is not None:
                        # Frozen official VLABench track episode: keep exact episode_config & random_init=False.
                        self._env = load_env(
                            self.upstream_task_name,
                            episode_config=copy.deepcopy(episode_cfg),
                            random_init=False,
                        )
                    else:
                        # load_env already invokes env.reset() + reset_wait_step; retry deterministically on
                        # rare random-layout spawn overlaps (PhysicsError: mjWARN_BADQACC) or upstream
                        # random_init asset-sampling bugs (e.g. mul_texture_entities style=None AttributeError),
                        # falling back to random_init=False on the final attempt.
                        self._env = load_env(self.upstream_task_name, random_init=(retry < 4))
                    break
                except Exception as exc:
                    last_exc = exc
                    is_physics = "PhysicsError" in type(exc).__name__ or "BADQACC" in str(exc)
                    is_random_init_bug = (episode_cfg is None) and (retry < 4) and isinstance(
                        exc, (AttributeError, ValueError, IndexError)
                    )
                    if not (is_physics or is_random_init_bug):
                        raise
            if self._env is None:
                assert last_exc is not None
                raise last_exc

            self._env_hooks = getattr(self._env, "_hooks", None)
            self._physics_proxy = getattr(self._env, "_physics_proxy", None)
            self._random_state = getattr(self._env, "_random_state", None)

            self.task_language = str(
                getattr(self._env.task, "get_instruction", lambda: "")()
                or getattr(self._env.task, "instruction", "")
                or ""
            )
            phys = getattr(self._env, "physics", None) or self._env._env.physics
            self.model = getattr(phys.model, "ptr", phys.model)
            self.data = getattr(phys.data, "ptr", phys.data)
            self._control_substeps = max(1, int(round(0.01 / max(float(self.model.opt.timestep), 1e-6))))

            all_joints = [
                (i, mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i) or "")
                for i in range(self.model.njnt)
            ]
            robot_obj = getattr(self._env, "robot", None)
            robot_jnames = [
                getattr(j, "full_identifier", str(j))
                for j in (getattr(robot_obj, "joints", None) or ())
            ]
            if robot_jnames:
                arm_j = [
                    (mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n), n)
                    for n in robot_jnames
                    if "finger" not in n and "gripper" not in n
                ]
                arm_j = [(i, n) for i, n in arm_j if i >= 0][:7]
            else:
                arm_j = [
                    (i, n)
                    for i, n in all_joints
                    if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
                    and "finger" not in n
                    and "gripper" not in n
                ][:7]
            if len(arm_j) != 7:
                raise RuntimeError(f"Expected 7 arm hinge joints in VLABench, found {arm_j}")
            self.joint_ids = np.array([i for i, _ in arm_j], dtype=int)
            self.joint_names = [n for _, n in arm_j]
            self.joint_qpos_idx = np.array([self.model.jnt_qposadr[i] for i in self.joint_ids], dtype=int)
            self.joint_qvel_idx = np.array([self.model.jnt_dofadr[i] for i in self.joint_ids], dtype=int)

            arm_set = set(self.joint_ids.tolist())
            arm_acts: list[int] = []
            grip_acts: list[int] = []
            robot_anames = [
                getattr(a, "full_identifier", str(a))
                for a in (getattr(robot_obj, "actuators", None) or ())
            ]
            if robot_anames:
                for aname in robot_anames:
                    aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                    if aid < 0:
                        continue
                    if "finger" in aname or "gripper" in aname:
                        grip_acts.append(aid)
                    elif len(arm_acts) < 7:
                        arm_acts.append(aid)
            if len(arm_acts) != 7:
                arm_acts = []
                grip_acts = []
                for aid in range(self.model.nu):
                    trnid = int(self.model.actuator_trnid[aid, 0])
                    aname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
                    if trnid in arm_set and len(arm_acts) < 7:
                        arm_acts.append(aid)
                    elif "finger" in aname or "gripper" in aname:
                        grip_acts.append(aid)
            if len(arm_acts) != 7:
                arm_acts = list(range(min(7, self.model.nu)))
            self.actuator_idx = np.array(arm_acts, dtype=int)
            # Convert VLABench Panda's upstream PD position actuators (gainprm=4500/3500/2000,
            # biastype=affine) to exact 1:1 direct-torque motors after reset_wait_step completes.
            for aid in self.actuator_idx:
                self.model.actuator_gaintype[aid] = mujoco.mjtGain.mjGAIN_FIXED
                self.model.actuator_biastype[aid] = mujoco.mjtBias.mjBIAS_NONE
                self.model.actuator_gainprm[aid, :] = 0.0
                self.model.actuator_gainprm[aid, 0] = 1.0
                self.model.actuator_biasprm[aid, :] = 0.0
                self.model.actuator_ctrllimited[aid] = 0
                self.model.actuator_forcelimited[aid] = 1
            self.torque_limits = _read_arm_torque_limits(self.model, self.actuator_idx, default_torque_limits)
            self.gripper_actuator_idx = np.array(grip_acts, dtype=int)
            # Detect whether both finger actuators take non-negative [0, 0.04] commands (VLABench Panda)
            # vs opposing-sign (+half, -half) commands.
            self._gripper_both_positive = bool(
                self.gripper_actuator_idx.size >= 2
                and float(self.model.actuator_ctrlrange[self.gripper_actuator_idx[0], 0]) >= 0.0
                and float(self.model.actuator_ctrlrange[self.gripper_actuator_idx[1], 0]) >= 0.0
            )

            if robot_jnames:
                grip_j = [
                    (mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n), n)
                    for n in robot_jnames
                    if "finger" in n or "gripper" in n
                ]
                grip_j = [(i, n) for i, n in grip_j if i >= 0]
            else:
                grip_j = [
                    (i, n)
                    for i, n in all_joints
                    if ("finger" in n or "gripper" in n)
                    and int(self.model.jnt_type[i])
                    in (int(mujoco.mjtJoint.mjJNT_SLIDE), int(mujoco.mjtJoint.mjJNT_HINGE))
                ]
            # Keep +Y opening finger (finger_joint1) at index 0 and -Y finger (finger_joint2) at index 1
            # so gripper_pad_offset_m = 0.5 * (q_left - q_right) matches +Y closing_axis_in_grip_site.
            if len(grip_j) >= 2 and "joint2" in grip_j[0][1] and "joint1" in grip_j[1][1]:
                grip_j[0], grip_j[1] = grip_j[1], grip_j[0]
            self.gripper_qpos_idx = np.array([self.model.jnt_qposadr[i] for i, _ in grip_j], dtype=int)
            self.gripper_qvel_idx = np.array([self.model.jnt_dofadr[i] for i, _ in grip_j], dtype=int)

            self.ee_site_id = -1
            self.ee_site_name = "franka/end_effector"
            for cand in ("franka/end_effector", "panda/end_effector", "end_effector"):
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, cand)
                if sid >= 0:
                    self.ee_site_id = sid
                    self.ee_site_name = cand
                    break
            if self.ee_site_id < 0:
                for sid in range(self.model.nsite):
                    sname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
                    low = sname.lower()
                    if low.endswith("/end_effector") and ("franka" in low or "panda" in low):
                        self.ee_site_id = sid
                        self.ee_site_name = sname
                        break
            if self.ee_site_id < 0:
                raise RuntimeError(
                    "Expected Franka end-effector site (e.g. 'franka/end_effector') in VLABench MuJoCo model"
                )

            self.ft_site_id = self.ee_site_id
            self.ft_site_name = self.ee_site_name
            # Use parent body of joint1 (franka/link0 at [0, -0.4, 0.78], +90 deg Z) rather than
            # dm_control's world-origin attachment frame (franka/ at [0, 0, 0]).
            j0_body = int(self.model.jnt_bodyid[int(self.joint_ids[0])])
            j0_parent = int(self.model.body_parentid[j0_body])
            self.base_body_id = j0_parent if j0_parent > 0 else int(self.model.body_rootid[j0_body])
            self.base_body = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.base_body_id) or "world"

            avail_cams = [
                c
                for c in (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i)
                    for i in range(self.model.ncam)
                )
                if c
            ]
            # dm_control prefixes robot-attached cameras with '/' (e.g. "franka/Franka_wrist_cam"),
            # which violates safe filename camera keys in obs/<capture_id>/<cam>_rgb.png. Map them
            # to clean public names ("wrist" for Franka_wrist_cam, '/' -> '_' otherwise).
            self._cam_public_to_mj: dict[str, str] = {}
            self._cam_mj_to_public: dict[str, str] = {}
            for mj_name in avail_cams:
                if mj_name == "franka/Franka_wrist_cam" and "wrist" not in self._cam_public_to_mj:
                    pub = "wrist"
                else:
                    pub = mj_name.replace("/", "_")
                if pub in self._cam_public_to_mj and self._cam_public_to_mj[pub] != mj_name:
                    pub = mj_name.replace("/", "__")
                self._cam_public_to_mj[pub] = mj_name
                self._cam_mj_to_public[mj_name] = pub

            if camera_names is not None:
                selected: list[str] = []
                for req_cam in camera_names:
                    pub = req_cam if req_cam in self._cam_public_to_mj else self._cam_mj_to_public.get(req_cam)
                    if pub is not None and pub not in selected:
                        selected.append(pub)
                self.camera_names = tuple(selected)
            else:
                preferred = [
                    c
                    for c in (
                        "forward",
                        "wrist",
                        "left",
                        "right",
                        "frontview",
                        "front",
                        "sideview",
                        "top",
                        "robot0_eye_in_hand",
                    )
                    if c in self._cam_public_to_mj
                ]
                self.camera_names = tuple(preferred or list(self._cam_public_to_mj.keys())[:4])

            self._gripper_target_width_m = GRIPPER_MAX_WIDTH_M
            mujoco.mj_forward(self.model, self.data)
            self.q_home = self.data.qpos[self.joint_qpos_idx].copy()
            self._t0 = float(self.data.time)
            self.control_step = 0
            self.sim_time_s = 0.0
            self._renderer: mujoco.Renderer | None = None
            self._renderer_size: tuple[int, int] | None = None
            self._checker_target: tuple[Any, str, bool, bool] | None = None
            self._last_checker_error: str | None = None
            self._juicers: list[Any] = self._find_juicer_entities()
            self._hide_button_touch_sites(phys)
            self._repair_order_condition_axes()
            self._refresh_juicer_states()
            self._resolve_checker()

        def _hide_button_touch_sites(self, phys: Any) -> None:
            """Hide upstream Button's opaque 1.01x touch-sensor site so _geom red->green feedback renders.

            Upstream ``VLABench/tasks/components/specific_entities/button.py`` builds a non-colliding
            touch site at ``1.01 * _geom.size`` with permanent opaque red ``rgba=[1, 0, 0, 1]`` and
            only updates ``_geom.rgba`` to green on activation, completely occluding the visual color
            change. Setting only ``site_rgba[sid, 3] = 0.0`` on ``Button`` entities leaves physics,
            touch-sensor geometry/readouts, verifier logic, and unrelated sites (e.g. CoffeeMachine
            ``fluid_sites``) bit-identical.
            """
            task_obj = getattr(self._env, "task", None)
            entities = getattr(task_obj, "entities", None)
            if not isinstance(entities, dict) or not callable(getattr(phys, "bind", None)):
                return
            for ent in entities.values():
                if type(ent).__name__ != "Button":
                    continue
                site = getattr(ent, "_site", None)
                if site is None:
                    continue
                try:
                    sid = int(phys.bind(site).element_id)
                except Exception:
                    continue
                if 0 <= sid < int(self.model.nsite):
                    self.model.site_rgba[sid, 3] = 0.0

        def _find_juicer_entities(self) -> list[Any]:
            """Collect upstream Juicer instances whose ``is_activate()`` lacks an ``after_substep()`` hook."""
            task_obj = getattr(self._env, "task", None)
            entities = getattr(task_obj, "entities", None)
            if not isinstance(entities, dict):
                return []
            found: list[Any] = []
            for ent in entities.values():
                if type(ent).__name__ == "Juicer" and callable(getattr(ent, "is_activate", None)):
                    found.append(ent)
            return found

        def _refresh_juicer_states(self) -> None:
            juicers = getattr(self, "_juicers", None)
            if not juicers:
                return
            phys_ref = getattr(self, "_physics_proxy", None) or getattr(self._env, "physics", None)
            if phys_ref is None:
                return
            for juicer in juicers:
                juicer.is_activate(phys_ref)

        def _repair_order_condition_axes(self) -> None:
            """Restore numeric ``OrderCondition.axis`` corrupted to ``[None]`` by upstream ``dm_task.init_conditions``."""
            if getattr(self, "upstream_task_name", "") not in ("set_dining_table", "book_rearrange"):
                return
            task_obj = getattr(self._env, "task", None)
            if task_obj is None:
                return
            cfg = getattr(task_obj, "config", None)
            order_cfg = (
                cfg.get("task", {}).get("conditions", {}).get("order")
                if isinstance(cfg, dict) and isinstance(cfg.get("task"), dict)
                and isinstance(cfg["task"].get("conditions"), dict)
                else None
            )
            cfg_axis = order_cfg.get("axis") if isinstance(order_cfg, dict) else None
            if not (isinstance(cfg_axis, list) and cfg_axis and all(isinstance(a, int) and a in (0, 1, 2) for a in cfg_axis)):
                return

            def _walk(node: Any) -> None:
                if node is None:
                    return
                if type(node).__name__ == "OrderCondition":
                    cur_axis = getattr(node, "axis", None)
                    if isinstance(cur_axis, list) and cur_axis and all(a is None for a in cur_axis):
                        node.axis = list(cfg_axis)
                for child in getattr(node, "conditions", None) or ():
                    _walk(child)

            _walk(getattr(task_obj, "conditions", None))

        def _apply_gripper_ctrl(self) -> None:
            if self.gripper_actuator_idx.size >= 2:
                half = 0.5 * self._gripper_target_width_m
                self.data.ctrl[self.gripper_actuator_idx[0]] = +half
                self.data.ctrl[self.gripper_actuator_idx[1]] = +half if self._gripper_both_positive else -half
            elif self.gripper_actuator_idx.size == 1:
                self.data.ctrl[self.gripper_actuator_idx[0]] = self._gripper_target_width_m

        def gripper_pad_offset_m(self) -> float:
            if self.gripper_qpos_idx.size >= 2:
                q_g = self.data.qpos[self.gripper_qpos_idx]
                if self._gripper_both_positive:
                    return float(0.5 * (abs(q_g[0]) - abs(q_g[1])))
                return float(0.5 * (q_g[0] + q_g[1]))
            return 0.0

        def _resolve_checker(self) -> None:
            self._checker_target = None
            task_obj = getattr(self._env, "task", None)
            if task_obj is None:
                self._last_checker_error = "vlabench_missing_task_checker: env.task is None"
                print(f"[vlabench_worker] {self._last_checker_error}", file=sys.stderr, flush=True)
                return
            _missing = object()
            for attr in ("is_finished", "check_success", "should_terminate_episode", "success"):
                if inspect.getattr_static(task_obj, attr, _missing) is _missing:
                    continue
                try:
                    val = getattr(task_obj, attr)
                except Exception as exc:
                    self._last_checker_error = f"vlabench_checker_resolve_error:{attr}:{type(exc).__name__}: {exc}"
                    print(f"[vlabench_worker] {self._last_checker_error}", file=sys.stderr, flush=True)
                    return
                if callable(val):
                    takes_physics = False
                    try:
                        sig = inspect.signature(val)
                        pos_params = [
                            p
                            for p in sig.parameters.values()
                            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                        ]
                        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
                        takes_physics = has_varargs or len(pos_params) >= 1
                    except (TypeError, ValueError):
                        takes_physics = True
                    self._checker_target = (task_obj, attr, True, takes_physics)
                    return
                if isinstance(val, (bool, np.bool_)):
                    self._checker_target = (task_obj, attr, False, False)
                    return
            self._last_checker_error = "vlabench_missing_task_checker: no valid success predicate on env.task"
            print(f"[vlabench_worker] {self._last_checker_error}", file=sys.stderr, flush=True)

        def _evaluate_task_success(self) -> tuple[bool, str | None]:
            if getattr(self, "_last_checker_error", None):
                return False, self._last_checker_error
            if not hasattr(self, "_checker_target"):
                self._resolve_checker()
                if getattr(self, "_last_checker_error", None):
                    return False, self._last_checker_error
            target = getattr(self, "_checker_target", None)
            if target is None:
                err = "vlabench_missing_task_checker: no valid success predicate found"
                self._last_checker_error = err
                return False, err
            task_obj, attr, is_callable, takes_physics = target
            try:
                if not is_callable:
                    raw = getattr(task_obj, attr)
                elif takes_physics:
                    phys = self._env.physics if hasattr(self._env, "physics") else self.data
                    raw = getattr(task_obj, attr)(phys)
                else:
                    raw = getattr(task_obj, attr)()
            except Exception as exc:
                err = f"vlabench_checker_exception:{attr}:{type(exc).__name__}: {exc}"
                self._last_checker_error = err
                print(f"[vlabench_worker] {err}", file=sys.stderr, flush=True)
                return False, err
            if not isinstance(raw, (bool, np.bool_)):
                err = f"vlabench_malformed_checker_result:{attr}: expected bool, got {type(raw).__name__}"
                self._last_checker_error = err
                print(f"[vlabench_worker] {err}", file=sys.stderr, flush=True)
                return False, err
            return bool(raw), None

        def dynamics_snapshot(self) -> dict[str, Any]:
            ee_pos, ee_R, ee_quat = self.ee_pose()
            ok, checker_err = self._evaluate_task_success()
            return {
                "control_step": self.control_step,
                "sim_time_s": self.sim_time_s,
                "q": self.data.qpos[self.joint_qpos_idx].copy(),
                "dq": self.data.qvel[self.joint_qvel_idx].copy(),
                "ee_pos": ee_pos,
                "ee_R": ee_R,
                "ee_quat_wxyz": ee_quat,
                "J": self.ee_jacobian(),
                "M": self.mass_matrix(),
                "bias": self.data.qfrc_bias[self.joint_qvel_idx].copy(),
                "wrench_f": np.zeros(3, dtype=np.float64),
                "wrench_t": np.zeros(3, dtype=np.float64),
                "gripper_width_m": self.gripper_width_m(),
                "gripper_target_width_m": self._gripper_target_width_m,
                "gripper_pad_offset_m": self.gripper_pad_offset_m(),
                **(
                    {"finger_qpos": self.data.qpos[self.gripper_qpos_idx].copy()}
                    if hasattr(self, "gripper_qpos_idx") and len(self.gripper_qpos_idx) > 0
                    else {}
                ),
                **(
                    {"finger_qvel": self.data.qvel[self.gripper_qvel_idx].copy()}
                    if hasattr(self, "gripper_qvel_idx") and len(self.gripper_qvel_idx) > 0
                    else {}
                ),
                "actuator_force": self.data.actuator_force[self.actuator_idx].copy(),
                "task_success": ok,
                "checker_error": checker_err,
            }

        def step_torque(self, cmd_torque: np.ndarray) -> dict[str, Any]:
            self._ensure_not_diverged()
            cmd = np.asarray(cmd_torque, dtype=np.float64).reshape(7)
            clipped = np.clip(cmd, -self.torque_limits, self.torque_limits)
            sat_ratio = float(np.max(np.abs(clipped) / self.torque_limits))
            for _ in range(self._control_substeps):
                self.data.ctrl[self.actuator_idx] = clipped
                self._apply_gripper_ctrl()
                self._step_mujoco_checked()
                if self._env_hooks is not None and self._physics_proxy is not None:
                    self._env_hooks.after_substep(self._physics_proxy, self._random_state)
                self._refresh_juicer_states()
            if self._env_hooks is not None and self._physics_proxy is not None:
                self._env_hooks.after_step(self._physics_proxy, self._random_state)
                self.data.ctrl[self.actuator_idx] = clipped
                self._apply_gripper_ctrl()
            self.control_step += 1
            self.sim_time_s = float(self.data.time) - self._t0
            snap = self.dynamics_snapshot()
            return {
                "step_out": {
                    "step": self.control_step,
                    "sim_time_s": self.sim_time_s,
                    "q": snap["q"],
                    "dq": snap["dq"],
                    "ee_pos": snap["ee_pos"],
                    "ee_quat_wxyz": snap["ee_quat_wxyz"],
                    "ee_vel": snap["J"] @ snap["dq"],
                    "cmd_torque": cmd,
                    "applied_torque": clipped,
                    "qfrc_actuator": self.data.qfrc_actuator[self.joint_qvel_idx].copy(),
                    "actuator_force": snap["actuator_force"],
                    "wrench_world": np.zeros(6, dtype=np.float64),
                    "force_norm_n": 0.0,
                    "torque_sat_ratio": sat_ratio,
                    "contacts": {
                        "min_link_clearance_m": None,
                        "closest_link": None,
                        "closest_obstacle": None,
                        "obstacle_contacts": [],
                        "arm_table_contacts": [],
                        "wiper_table_contact": False,
                    },
                    "newly_wiped": 0,
                    "wiped_count": 0,
                    "total_markers": 0,
                    "gripper_width_m": snap["gripper_width_m"],
                    "task_success": snap["task_success"],
                },
                "snap": snap,
            }

        def camera_calibration(self, camera_name: str, *, resolution: tuple[int, int] | None = None) -> dict[str, Any]:
            mj_name = self._cam_public_to_mj.get(camera_name, camera_name)
            cal = super().camera_calibration(mj_name, resolution=resolution)
            if "name" in cal:
                cal["name"] = camera_name
            return cal

        def render_cameras(
            self,
            camera_names: tuple[str, ...] | list[str] | None = None,
            *,
            resolution: tuple[int, int] | None = None,
        ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, dict[str, Any]]]:
            pub_names = list(self.camera_names if camera_names is None else camera_names)
            mj_names = [self._cam_public_to_mj.get(name, name) for name in pub_names]
            raw_out, raw_cals = super().render_cameras(mj_names, resolution=resolution)
            out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            cals: dict[str, dict[str, Any]] = {}
            for pub, mj in zip(pub_names, mj_names):
                if mj in raw_out:
                    out[pub] = raw_out[mj]
                if mj in raw_cals:
                    cal = dict(raw_cals[mj])
                    if "name" in cal:
                        cal["name"] = pub
                    cals[pub] = cal
            return out, cals

        def export_robot_only_xml(self) -> str:
            with tempfile.NamedTemporaryFile("r+", suffix=".xml") as tmp:
                mujoco.mj_saveLastXML(tmp.name, self.model)
                tmp.seek(0)
                full_xml = tmp.read()
            root = ET.fromstring(full_xml)
            wb = root.find("worldbody")
            robot_prefixes = ("robot0", "gripper0", "panda", "franka", self.base_body)
            if wb is not None:
                for child in list(wb):
                    cname = child.get("name", "")
                    if child.tag == "body" and any(cname.startswith(p) for p in robot_prefixes if p):
                        continue
                    selected_mj_cams = {self._cam_public_to_mj.get(c, c) for c in self.camera_names}
                    if child.tag in ("light", "camera") and (cname in self.camera_names or cname in selected_mj_cams):
                        continue
                    wb.remove(child)
                # Strip dm_control hashed external mesh/material references so robot_only_xml is
                # 100% self-contained while preserving exact kinematics, inertials, and box fingertips.
                for parent in list(wb.iter()):
                    for ch in list(parent):
                        if ch.tag != "geom":
                            continue
                        if ch.get("mesh") or ch.get("type") == "mesh":
                            if ch.get("group") == "2" or ch.get("contype") == "0":
                                parent.remove(ch)
                            else:
                                ch.attrib.pop("mesh", None)
                                ch.attrib.pop("material", None)
                                ch.set("type", "sphere")
                                ch.set("size", "0.025")
                        else:
                            ch.attrib.pop("material", None)
            asset = root.find("asset")
            if asset is not None:
                root.remove(asset)
            kept = {el.get("name") for el in (wb.iter() if wb is not None else ()) if el.get("name")}
            for sec_name in ("actuator", "sensor", "equality", "tendon", "contact", "keyframe"):
                sec = root.find(sec_name)
                if sec is not None:
                    for child in list(sec):
                        attrs = " ".join(str(v) for v in child.attrib.values())
                        if not (
                            any(p and p in attrs for p in robot_prefixes)
                            or any(k in attrs for k in (kept or {"robot0"}))
                        ):
                            sec.remove(child)
            act = root.find("actuator")
            if act is not None:
                arm_act_names = {
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, int(aid)) or ""
                    for aid in self.actuator_idx
                }
                for child in list(act):
                    if child.get("name", "") in arm_act_names:
                        child.set("gaintype", "fixed")
                        child.set("biastype", "none")
                        child.set("gainprm", "1 0 0")
                        child.set("biasprm", "0 0 0")
                        child.attrib.pop("ctrllimited", None)
                        child.attrib.pop("ctrlrange", None)
            xml_str = ET.tostring(root, encoding="unicode")
            _m = mujoco.MjModel.from_xml_string(xml_str)
            assert _m.nq <= 16, f"Robot-only MJCF leaked VLABench scene DoFs: nq={_m.nq}"
            return xml_str

        def _extract_task_checker_source(self) -> str:
            """Extract static, zero-GT VLABench predicate source strictly from unbound class methods."""
            target = getattr(self, "_checker_target", None)
            if target is None:
                return ""
            task_obj, attr, is_callable, _ = target
            if not is_callable:
                return ""
            task_cls = type(task_obj)
            primary_fn = getattr(task_cls, attr, None)
            if not callable(primary_fn):
                return ""

            extra: list[tuple[tuple[str, str, str], Any]] = []

            def _add_cls_method(cls: type | None, method_name: str) -> None:
                if cls is None:
                    return
                fn = getattr(cls, method_name, None)
                raw = getattr(fn, "__func__", fn)
                mod = str(getattr(raw, "__module__", "") or "")
                qual = str(getattr(raw, "__qualname__", "") or "")
                if callable(fn) and mod.startswith("VLABench.") and qual:
                    extra.append(((mod, qual, method_name), fn))

            # Include inherited VLABench checker overrides along task_cls.__mro__ (since obj=None
            # prevents super() resolution from touching any per-episode instance state).
            for base in task_cls.__mro__[1:]:
                if attr in base.__dict__ and str(getattr(base, "__module__", "")).startswith("VLABench."):
                    _add_cls_method(base, attr)

            # Include task-specific after_step when defined in VLABench (e.g. HangPictureTask latch).
            after_step_fn = getattr(task_cls, "after_step", None)
            if callable(after_step_fn) and str(getattr(after_step_fn, "__module__", "")).startswith("VLABench.tasks."):
                _add_cls_method(task_cls, "after_step")

            # Walk static condition class types only (never read entity names, coordinates, or configs).
            # Include both .conditions (ConditionSet) and .condition_sets (OrCondition).
            cond_classes: set[type] = set()

            def _collect_cond_classes(node: Any) -> None:
                if node is None:
                    return
                cond_classes.add(type(node))
                for child_attr in ("conditions", "condition_sets"):
                    for child in getattr(node, child_attr, None) or ():
                        _collect_cond_classes(child)

            _collect_cond_classes(getattr(task_obj, "conditions", None))
            cond_names = {c.__name__ for c in cond_classes}
            for c in sorted(cond_classes, key=lambda cls: (cls.__module__, cls.__qualname__)):
                _add_cls_method(c, "is_met")

            # Add static entity predicate methods strictly by canonical task / condition type
            # (never inspect randomly sampled target/distractor entity instances).
            try:
                from VLABench.tasks.components.container import (  # type: ignore[import-untyped]
                    CommonContainer,
                    ContainerWithDoor,
                    FlatContainer,
                )
            except Exception:
                CommonContainer, ContainerWithDoor, FlatContainer = None, None, None  # type: ignore[assignment]
            try:
                from VLABench.tasks.components.entity import Entity  # type: ignore[import-untyped]
            except Exception:
                Entity = None  # type: ignore[assignment]
            if cond_names & {"ContainCondition", "NotContainCondition", "AboveCondition"}:
                _add_cls_method(CommonContainer, "contain")
                _add_cls_method(FlatContainer, "contain")
            if "IsGraspedCondition" in cond_names:
                _add_cls_method(Entity, "is_grasped")

            canonical = str(getattr(self, "upstream_task_name", "") or "").strip().lower()
            static_entity_imports: list[tuple[str, str, tuple[str, ...]]] = []
            if canonical == "select_painting" or (canonical != "make_juice" and "ButtonPressedCondition" in cond_names):
                static_entity_imports.append(
                    (
                        "VLABench.tasks.components.specific_entities.button",
                        "Button",
                        ("_update_activation", "after_substep", "is_pressed"),
                    )
                )
            if canonical == "make_juice":
                static_entity_imports.append(
                    ("VLABench.tasks.components.specific_entities.interactive_containers", "Juicer", ("is_activate", "is_pressed"))
                )
            if canonical == "get_coffee":
                static_entity_imports.append(
                    ("VLABench.tasks.components.specific_entities.interactive_containers", "CoffeeMachine", ("after_substep", "is_activate", "is_pressed"))
                )
            if canonical == "heat_food":
                static_entity_imports.append(
                    ("VLABench.tasks.components.specific_entities.interactive_containers", "Microwave", ("is_activate", "is_pressed", "is_closed"))
                )
                _add_cls_method(ContainerWithDoor, "is_closed")
            if canonical == "cool_drink":
                _add_cls_method(ContainerWithDoor, "is_closed")
            if canonical == "select_billiards":
                static_entity_imports.append(
                    ("VLABench.tasks.components.specific_entities.common_containers", "BilliardTable", ("contain",))
                )

            import importlib

            for mod_name, cls_name, methods in static_entity_imports:
                try:
                    mod = importlib.import_module(mod_name)
                    ent_cls = getattr(mod, cls_name, None)
                    for mname in methods:
                        _add_cls_method(ent_cls, mname)
                except Exception:
                    pass

            extra.sort(key=lambda item: item[0])
            return extract_task_checker_source(
                primary_fn,
                obj=None,
                extra_callables=[fn for _, fn in extra],
                allowed_module_prefixes=("VLABench.",),
            )

        def init_metadata(self) -> dict[str, Any]:
            self._robot_only_xml = self.export_robot_only_xml()
            self._ik_model: mujoco.MjModel | None = None
            self._ik_ee_site_id: int = -1
            # VLABench panda.xml leaves arm hinge joints unlimited (jnt_limited=0, jnt_range=[0, 0]).
            # Report [-2*pi, 2*pi] (shared with _safe_ik_joint_bounds) so robot_spec.json, joint_pd,
            # solve_ik, and cuRobo URDF limits are mutually consistent.
            j_lims = np.empty((len(self.joint_ids), 2), dtype=np.float64)
            periodic_joints: list[bool] = []
            any_unlimited = False
            hinge_type = int(mujoco.mjtJoint.mjJNT_HINGE)
            for k, jid in enumerate(self.joint_ids):
                jid_i = int(jid)
                lo, hi = float(self.model.jnt_range[jid_i, 0]), float(self.model.jnt_range[jid_i, 1])
                is_limited = bool(self.model.jnt_limited[jid_i])
                if is_limited and lo < hi:
                    j_lims[k] = (lo, hi)
                    periodic_joints.append(False)
                else:
                    any_unlimited = True
                    periodic_joints.append((not is_limited) and int(self.model.jnt_type[jid_i]) == hinge_type)
                    j_lims[k] = (-UNLIMITED_JOINT_PLAN_BOUND_RAD, UNLIMITED_JOINT_PLAN_BOUND_RAD)
            return {
                "task_name": self.task_name,
                "task_language": self.task_language,
                "camera_names": self.camera_names,
                "q_home": self.q_home,
                "base_body": self.base_body,
                "base_to_world": self.base_to_world(),
                "joint_names": self.joint_names,
                "joint_limits_rad": j_lims,
                "periodic_joints": periodic_joints,
                "arm_joints_unlimited_in_sim": any_unlimited,
                "torque_limits_nm": self.torque_limits.tolist(),
                "ee_site_name": self.ee_site_name,
                "ft_site_name": self.ft_site_name,
                "has_ft_sensor": False,
                "physics_dt_s": float(self.model.opt.timestep),
                "control_substeps": int(self._control_substeps),
                "cameras": {c: self.camera_calibration(c) for c in self.camera_names},
                "robot_only_xml": self._robot_only_xml,
                "task_checker_source": self._extract_task_checker_source(),
                "snap": self.dynamics_snapshot(),
            }

    def make_session(req: dict[str, Any]) -> _VLABenchSimSession:
        return _VLABenchSimSession(
            task_name=str(req["task_name"]),
            seed=int(req["seed"]),
            render_offscreen=bool(req.get("render_offscreen", True)),
            image_width=int(req.get("image_width", 320)),
            image_height=int(req.get("image_height", 240)),
            camera_names=req.get("camera_names"),
            suite=req.get("suite"),
        )

    run_torque_worker(sys.stdin.buffer, proto_out, make_session, "Truncated VLABench RPC payload on stdin")


if __name__ == "__main__":
    _vlabench_worker_main()
    raise SystemExit(0)


# ---------------------------------------------------------------------------
# Parent control_v1 adapter (runs in parent ETA process)
# ---------------------------------------------------------------------------

from ._subprocess_env import (  # noqa: E402
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    SubprocessMujocoControlEnv,
    resolve_subprocess_python,
    sanitize_instruction_no_coords,
)

DEFAULT_VLABENCH_PYTHON_CANDIDATES: tuple[Path, ...] = (
    Path("/var/tmp/eta-sim/vlabench/runtime/.venv/bin/python"),
    Path("/opt/vlabench/.venv/bin/python"),
)


def _maybe_stage_vlabench_bundle_from_oss() -> Path | None:
    """Resolve an existing local VLABench Python interpreter if present."""
    if os.environ.get("ETA_VLABENCH_PYTHON", "").strip():
        return None
    sim_root = Path(os.environ.get("ETA_SIM_ROOT", "/var/tmp/eta-sim"))
    target_py = sim_root / "vlabench" / "runtime" / ".venv" / "bin" / "python"
    if target_py.exists() and os.access(target_py, os.X_OK):
        return target_py
    for cand in DEFAULT_VLABENCH_PYTHON_CANDIDATES:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    return None

VLABENCH_PRIMITIVE_TASKS: tuple[str, ...] = (
    "select_fruit",
    "select_painting",
    "select_mahjong",
    "select_toy",
    "select_chemistry_tube",
    "add_condiment",
    "select_book",
    "select_drink",
    "insert_flower",
    "select_billiards",
    "select_ingredient",
    "select_poker",
    "cool_drink",
    "heat_food",
)

VLABENCH_COMPOSITE_TASKS: tuple[str, ...] = (
    "play_mahjong",
    "cluster_book",
    "cluster_drink",
    "cook_dishes",
    "book_rearrange",
    "set_dining_table",
    "make_juice",
    "get_coffee",
)

VLABENCH_CURATED_TASKS: tuple[str, ...] = VLABENCH_PRIMITIVE_TASKS + VLABENCH_COMPOSITE_TASKS

VLABENCH_TASK_TO_SUITE: dict[str, str] = {
    **{t: "primitive" for t in VLABENCH_PRIMITIVE_TASKS},
    **{t: "composite" for t in VLABENCH_COMPOSITE_TASKS},
    "select_nth_largest_poker": "primitive",
    "select_unique_type_mahjong": "primitive",
    "rearrange_book": "composite",
    "serve_tea": "composite",
    "set_study_table": "composite",
    "rearrange_tube": "composite",
    "texas_holdem": "composite",
    "play_texas_holdem": "composite",
    "hammer_nail_and_hang_picture": "composite",
    "take_chemistry_experiment": "composite",
    "hang_picture": "composite",
    "hang_picture_on_specific_nail": "composite",
}

def canonicalize_vlabench_task_name(task_name: str) -> str:
    """Resolve VLABench task aliases to their canonical registered upstream task name."""
    key = task_name.strip().lower()
    return _VLABENCH_UPSTREAM_TASK_ALIASES.get(key, key)


# Exact VLABench Panda CAD geometry in the ``franka/end_effector`` site frame
# (verified against OpenMOSS/VLABench panda.xml, hand.stl, and finger.stl in MuJoCo).
# Unlike RoboSuite/LIBERO/RoboCasa ``grip_site`` (rotated -90 deg Z -> +/-X jaws),
# VLABench ``franka/end_effector`` is aligned with ``franka/hand`` ([0, 0, 0.093], identity),
# so the parallel fingers open/close along local +Y.
_VLABENCH_GRIPPER_GEOMETRY: dict[str, Any] = {
    "grip_site": (
        "Franka end_effector reference (nominal open pad midpoint at [0, 0.001, 0.0064] m; "
        "reported joint opening exceeds nominal inner pad gap by 3 mm)"
    ),
    "width_range_m": [0.0, 0.08],
    "closing_axis_in_grip_site": [0.0, 1.0, 0.0],
    "finger_pad_center_in_grip_site_at_open_m": [
        [0.0, 0.0435, 0.0064],
        [0.0, -0.0415, 0.0064],
    ],
    "finger_pad_half_extents_in_grip_site_m": [0.008, 0.004, 0.008],
    "finger_tip_overhang_past_grip_site_z_m": 0.01925,
    "palm_box_in_grip_site_m": {
        "center": [0.0, -0.0018, -0.0730],
        "half_extents": [0.0320, 0.1023, 0.0460],
    },
    "default_downward_closing_world_axis": "+/-X (tool +z -> world -z, fingers close along world X)",
    "yaw90_downward_closing_world_axis": "+/-Y (tool +z -> world -z, fingers close along world Y)",
}


# Single canonical source of truth for VLABench public terminal contracts & clarifications.
# Keyed strictly by canonical upstream task name (zero hidden-target names or scene coordinates).
VLABENCH_TASK_CONTRACTS: dict[str, dict[str, Any]] = {
    "select_fruit": {
        "clarification": "Place the matching fruit inside the designated target container.",
        "clauses": ["contain(target_container, target_fruit)"],
    },
    "select_painting": {
        "clarification": (
            "Do not grasp the painting; press the button associated with the matching painting "
            "continuously with 0.01-100 N contact force (inclusive) for at least 11 consecutive "
            "physics substeps and keep pressing at submit (force < 0.01 N, > 100 N, or releasing "
            "resets the button)."
        ),
        "clauses": [
            "button_pressed(associated_button)",
            "0.01 <= button_contact_force_n <= 100.0 for >= 11 consecutive physics substeps at submit",
        ],
        "tolerances": {
            "button_force_min_n": 0.01,
            "button_force_max_n": 100.0,
            "min_consecutive_substeps": 11,
        },
    },
    "select_mahjong": {
        "clarification": (
            "Place the matching mahjong tile inside the designated target container/tray "
            "(inspect tile faces via wrist-camera view if needed)."
        ),
        "clauses": ["contain(target_container, target_mahjong_tile)"],
    },
    "select_unique_type_mahjong": {
        "clarification": (
            "Identify the single mahjong tile whose suit appears only once among the tiles on the "
            "table (inspect tile faces via wrist-camera view if needed) and place it onto the "
            "designated target placemat/container."
        ),
        "clauses": ["contain(target_container, unique_suit_mahjong_tile)"],
    },
    "select_toy": {
        "clarification": "Place the matching toy inside the designated target container.",
        "clauses": ["contain(target_container, target_toy)"],
    },
    "select_chemistry_tube": {
        "clarification": "Remove the matching chemistry tube completely outside its original rack/container.",
        "clauses": ["not_contain(init_container, target_tube)"],
    },
    "add_condiment": {
        "clarification": (
            "Hold the matching condiment bottle above the dish and tilted so its top sits below "
            "its bottom (pouring pose) at submit — do not set it back down upright before submitting."
        ),
        "clauses": [
            "pour(target_condiment, z_bottom - z_top > 0.0)",
            "above(target_condiment, target_dish)",
        ],
        "tolerances": {"pour_z_bottom_minus_top_strict_gt_m": 0.0},
    },
    "select_book": {
        "clarification": "Remove the matching book completely outside its original shelf/container.",
        "clauses": ["not_contain(init_container, target_book)"],
    },
    "select_drink": {
        "clarification": "Remove the matching drink completely outside its original container.",
        "clauses": ["not_contain(init_container, target_drink)"],
    },
    "insert_flower": {
        "clarification": "Insert the matching flower stem inside the target vase (clear the vase rim before lowering).",
        "clauses": ["contain(target_vase, target_flower)"],
    },
    "select_billiards": {
        "clarification": (
            "Place the matching billiard ball into the middle pocket on the +X side "
            "(left middle pocket in the forward camera view), which is the pocket checked by "
            "the upstream BilliardTable verifier."
        ),
        "clauses": ["contain(billiards_table[container_mid_1], target_ball)"],
    },
    "select_ingredient": {
        "clarification": "Take the matching ingredient out of its initial container and place it inside the designated target container.",
        "clauses": ["contain(target_container, target_ingredient)"],
    },
    "select_poker": {
        "clarification": (
            "Keep the matching playing card grasped by the gripper and lifted to body-origin "
            "world Z >= 0.90 m at submit (do not release it onto the table)."
        ),
        "clauses": [
            "is_grasped(franka, target_card)",
            "target_card_z >= 0.90",
        ],
        "tolerances": {"lift_target_z_min_m": 0.9},
    },
    "select_nth_largest_poker": {
        "clarification": (
            "Rank playing cards with 2 lowest through King (13) and Ace highest (14). Keep the "
            "requested nth-largest card grasped by the gripper and lifted to body-origin world "
            "Z >= 0.90 m at submit (do not release it onto the table)."
        ),
        "clauses": [
            "is_grasped(franka, target_card)",
            "target_card_z >= 0.90",
        ],
        "tolerances": {"lift_target_z_min_m": 0.9},
    },
    "cool_drink": {
        "clarification": "Place the matching drink inside the refrigerator and close the refrigerator door at submit.",
        "clauses": [
            "contain(fridge, target_drink)",
            "fridge.is_closed()",
        ],
    },
    "heat_food": {
        "clarification": (
            "Place the matching food inside the microwave, close the microwave door, and keep "
            "contacting the microwave start_button at submit (non-latching geom contact)."
        ),
        "clauses": [
            "contain(microwave, target_food)",
            "microwave.is_closed()",
            "microwave.is_activate() (geom contact on start_button at submit)",
        ],
    },
    "play_mahjong": {
        "clarification": "Keep the candidate mahjong tile that completes the winning hand grasped by the gripper at submit.",
        "clauses": ["is_grasped(franka, winning_candidate_tile)"],
    },
    "cluster_book": {
        "clarification": (
            "Group the books by category onto the two separate shelf layers "
            "(either category-to-layer assignment is accepted)."
        ),
        "clauses": [
            "(contain(shelf[layer=0], category_1) AND contain(shelf[layer=1], category_2)) "
            "OR (contain(shelf[layer=1], category_1) AND contain(shelf[layer=0], category_2))"
        ],
    },
    "cluster_drink": {
        "clarification": (
            "Group the drinks by category into the two separate target containers "
            "(either category-to-container assignment is accepted)."
        ),
        "clauses": [
            "(contain(container_0, category_1) AND contain(container_1, category_2)) "
            "OR (contain(container_1, category_1) AND contain(container_0, category_2))"
        ],
    },
    "cook_dishes": {
        "clarification": "Place all required recipe ingredients inside the designated plate/container.",
        "clauses": ["contain(target_container, required_recipe_ingredients)"],
    },
    "book_rearrange": {
        "clarification": (
            "Place the books inside the bookshelf ordered chronologically by publication year along "
            "strictly increasing world X (-X oldest to +X newest, aligned in Y/Z)."
        ),
        "clauses": [
            "contain(target_shelf, target_books)",
            "order(target_books_chronological, axis=[0], offset=0.1)",
        ],
        "tolerances": {"order_axis": [0], "other_axis_signed_offset_lt_m": 0.1},
        "eta_override": (
            "Restores numeric OrderCondition.axis=[0] from task config (upstream dm_task.init_conditions "
            "erroneously resolves list-valued axis=[0] as entity names into [None]); preserves upstream "
            "strict increasing X and signed offset < 0.1 m checks."
        ),
    },
    "set_dining_table": {
        "clarification": (
            "Arrange knife, plate, and fork in strictly increasing world X order "
            "(knife at smallest world X, plate in the middle, fork at largest world X, aligned in Y/Z)."
        ),
        "clauses": ["order([knife, plate, fork], axis=[0], offset=0.1)"],
        "tolerances": {"order_axis": [0], "other_axis_signed_offset_lt_m": 0.1},
        "eta_override": (
            "Restores numeric OrderCondition.axis=[0] from task config (upstream dm_task.init_conditions "
            "erroneously resolves list-valued axis=[0] as entity names into [None]); preserves upstream "
            "strict increasing X and signed offset < 0.1 m checks."
        ),
    },
    "make_juice": {
        "clarification": (
            "Place the matching fruit inside the juicer chamber and keep contacting the juicer "
            "start_button at submit (non-latching geom contact)."
        ),
        "clauses": [
            "contain(juicer, target_fruit)",
            "juicer.is_pressed() (geom contact on start_button at submit)",
        ],
        "eta_override": (
            "Restores upstream Juicer.is_activate(physics) contact-state refresh after each physics "
            "substep (upstream Juicer defines is_activate() without an after_substep() hook); preserves "
            "instantaneous non-latching contact semantics."
        ),
    },
    "get_coffee": {
        "clarification": (
            "Place the mug inside the coffee machine drip tray and keep contacting the coffee "
            "machine start_button at submit (non-latching geom contact)."
        ),
        "clauses": [
            "contain(coffee_machine, target_mug)",
            "coffee_machine.is_pressed() (geom contact on start_button at submit)",
        ],
    },
    "put_box_on_painting": {
        "clarification": "Place the box onto the matching painting.",
        "clauses": ["contain(target_painting, target_box)"],
    },
    "hang_picture_on_specific_nail": {
        "clarification": (
            "Bring the matching painting's grasp keypoint within 0.05 m of the specified target nail "
            "keypoint (latched once reached during the episode)."
        ),
        "clauses": ["min_t ||painting_grasp_kp(t) - target_nail_kp(t)||_2 < 0.05"],
        "tolerances": {"nail_distance_lt_m": 0.05},
        "latched_success": True,
    },
    "texas_holdem": {
        "clarification": "Place all cards forming the strongest Texas Hold'em hand onto the target placemat/container.",
        "clauses": ["contain(target_container, strongest_hand_cards)"],
    },
    "hammer_nail_and_hang_picture": {
        "clarification": (
            "Drive the loose nail into the wall so its slide joint stays within [0.05, 0.08] m at "
            "submit, and bring the matching painting's grasp keypoint within 0.05 m of that nail "
            "keypoint (painting-on-nail proximity latches once reached, while the nail joint must "
            "remain in range at submit)."
        ),
        "clauses": [
            "joint_in_range(target_nail, [0.05, 0.08]) at submit",
            "min_t ||painting_grasp_kp(t) - target_nail_kp(t)||_2 < 0.05 (latched)",
        ],
        "tolerances": {
            "nail_joint_range_m": [0.05, 0.08],
            "nail_distance_lt_m": 0.05,
        },
    },
    "take_chemistry_experiment": {
        "clarification": (
            "For each required reagent tube, pour it above the designated target beaker/container "
            "(hold the tube above the container and tilted so z_bottom > z_top); each tube's "
            "pouring step latches asynchronously once satisfied."
        ),
        "clauses": [
            "asyn_sequence([pour(target_tube_i, z_bottom - z_top > 0.0), above(target_tube_i, target_container)])"
        ],
        "tolerances": {"pour_z_bottom_minus_top_strict_gt_m": 0.0},
        "latched_success": True,
    },
}

# Backwards-compatible clarification lookup derived directly from VLABENCH_TASK_CONTRACTS.
VLABENCH_AUDITED_CLARIFICATIONS: dict[str, str] = {
    **{name: str(spec["clarification"]) for name, spec in VLABENCH_TASK_CONTRACTS.items()},
    **{
        alias: str(VLABENCH_TASK_CONTRACTS[target]["clarification"])
        for alias, target in _VLABENCH_UPSTREAM_TASK_ALIASES.items()
        if target in VLABENCH_TASK_CONTRACTS
    },
}


def resolve_vlabench_variant(variant: str) -> tuple[str, str] | None:
    """Parse ``vlabench:<task>`` or ``vlabench:<suite>:<task>`` (including official tracks)."""
    raw = variant.strip()
    if not raw.lower().startswith("vlabench:"):
        return None
    rest = raw.split(":", 1)[1].strip()
    if not rest:
        raise ValueError(
            f"Invalid VLABench variant {variant!r}; expected 'vlabench:<task>' or 'vlabench:<suite>:<task>'"
        )
    parts = [p.strip() for p in rest.split(":")]
    valid_suites = ("primitive", "composite", *VLABENCH_OFFICIAL_TRACKS)
    if len(parts) == 1:
        task_name = parts[0]
        suite = VLABENCH_TASK_TO_SUITE.get(task_name.lower(), "primitive")
    elif len(parts) == 2:
        suite, task_name = parts[0].lower(), parts[1]
        if suite not in valid_suites:
            raise ValueError(
                f"Unknown VLABench suite {suite!r}; expected one of {valid_suites}"
            )
    else:
        raise ValueError(
            f"Invalid VLABench variant {variant!r}; expected 'vlabench:<task>' or 'vlabench:<suite>:<task>'"
        )
    if not task_name:
        raise ValueError(f"Empty VLABench task name in {variant!r}")
    return suite, task_name


def build_audited_vlabench_instruction(
    *,
    task_name: str,
    raw_language: str = "",
    suite: str | None = None,
) -> str:
    """Build a concise, zero-leak VLABench instruction from the canonical task contract."""
    import re

    key = task_name.strip().lower()
    canonical = canonicalize_vlabench_task_name(key)
    resolved_suite = suite or VLABENCH_TASK_TO_SUITE.get(canonical, VLABENCH_TASK_TO_SUITE.get(key, "primitive"))
    base = raw_language.strip().rstrip(".")
    # Upstream select_billiards emits "put the <ball> in any hole" while BilliardTable._build
    # hardcodes target_hole="container_mid_1". Replace only the contradictory destination while
    # preserving the ball clue (leaving select_billiards_spatial untouched).
    if canonical == "select_billiards" and base:
        base = re.sub(
            r"\bin\s+any\s+hole\b",
            "into the middle pocket on the +X side (left middle pocket in the forward camera view)",
            base,
            flags=re.IGNORECASE,
        )
    # Upstream Track-3 select_painting emits "Grasp ..." / "Please grasp ..." while the verifier
    # checks ButtonPressedCondition. Replace the leading verb while preserving the semantic clue.
    if canonical == "select_painting" and base:
        base = re.sub(
            r"^(please\s+)?grasp\b",
            lambda m: f"{m.group(1)}select" if m.group(1) else "Select",
            base,
            count=1,
            flags=re.IGNORECASE,
        )
    contract = VLABENCH_TASK_CONTRACTS.get(canonical)
    clarification = str(contract["clarification"]) if contract is not None else ""
    if base and clarification:
        body = f"{base}. {clarification}"
    elif base:
        body = f"{base}."
    elif clarification:
        body = clarification
    else:
        body = f"Complete {canonical}."
    return sanitize_instruction_no_coords(f"[vlabench:{resolved_suite}:{key}] {body}")


class VLABenchEnv(SubprocessMujocoControlEnv):
    """Drop-in ``control_v1`` MuJoCo adapter for VLABench semantic & composite tasks."""

    benchmark_label = "vlabench"
    robot_xml_filename = "panda_gripper.xml"
    robot_name = "Franka Panda (7-DoF + Parallel Gripper, VLABench)"
    embodiment = "franka_panda"
    has_ft_sensor: bool = False

    def __init__(
        self,
        *,
        task_name: str,
        suite: str | None = None,
        variant: str | None = None,
        seed: int = 0,
        render_offscreen: bool = True,
        camera_names: tuple[str, ...] | None = None,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        image_height: int = DEFAULT_IMAGE_HEIGHT,
        worker_script: Path | None = None,
        rpc_timeout_s: float | None = None,
    ) -> None:
        canonical = task_name.strip()
        if not canonical:
            raise ValueError("VLABench task_name must be non-empty")
        self.task_suite = suite or VLABENCH_TASK_TO_SUITE.get(canonical.lower(), "primitive")
        staged_py = _maybe_stage_vlabench_bundle_from_oss()
        candidates = (
            (staged_py, *DEFAULT_VLABENCH_PYTHON_CANDIDATES)
            if staged_py is not None
            else DEFAULT_VLABENCH_PYTHON_CANDIDATES
        )
        py_path = resolve_subprocess_python(
            env_var="ETA_VLABENCH_PYTHON",
            candidates=candidates,
            benchmark_name="VLABench",
        )
        script = worker_script or Path(__file__).resolve()
        worker_cmd = [str(script)] if worker_script is not None else [str(script), "--worker"]
        extra_env: dict[str, str] = {}
        if os.environ.get("ETA_VLABENCH_ASSET_ROOT"):
            extra_env["VLABENCH_ROOT"] = os.environ["ETA_VLABENCH_ASSET_ROOT"]
        is_composite = (
            self.task_suite == "composite"
            or VLABENCH_TASK_TO_SUITE.get(canonicalize_vlabench_task_name(canonical), "primitive") == "composite"
        )
        super().__init__(
            py_path=py_path,
            worker_cmd=worker_cmd,
            init_payload={
                "op": "init",
                "task_name": canonical,
                "suite": self.task_suite,
                "seed": int(seed),
                "render_offscreen": bool(render_offscreen),
                "image_width": int(image_width),
                "image_height": int(image_height),
                "camera_names": camera_names,
            },
            variant=variant or f"vlabench:{canonical}",
            task_name=canonical,
            seed=int(seed),
            task_family="vlabench_manipulation",
            max_episode_time_s=90.0 if is_composite else 60.0,
            render_offscreen=render_offscreen,
            image_width=image_width,
            image_height=image_height,
            extra_env=extra_env or None,
            rpc_timeout_s=rpc_timeout_s,
        )

    def _extra_robot_spec_fields(self) -> dict[str, Any]:
        from ._curobo_model import PANDA_HAND_TO_VLABENCH_EE_TRANSFORM
        from .controllers import select_nearest_antipodal_downward_presets

        ref_quat = self.ee_pose()[2] if getattr(self, "_snap", None) else None
        presets = select_nearest_antipodal_downward_presets(ref_quat)
        # VLABench franka/end_effector has local +Y jaw closing (vs RoboSuite local +X),
        # so world-X and world-Y downward presets are swapped relative to select_nearest_antipodal_downward_presets.
        qx, qy = presets["jaws_world_y"], presets["jaws_world_x"]
        init_meta = getattr(self, "_init_meta", {})
        extra: dict[str, Any] = {
            "task_suite": self.task_suite,
            "semantic_world_knowledge": True,
            "has_ft_sensor": False,
            "physics_dt_s": float(getattr(self, "_physics_dt_s", 0.002)),
            "control_substeps": int(getattr(self, "_control_substeps", 5)),
            "variant_family": "panda_vlabench_manipulation_v1",
            "curobo_tool_frame": "end_effector",
            "downward_quat_presets": {
                "jaws_world_x": qx,
                "jaws_world_y": qy,
                "approach_local_axis": [0.0, 0.0, 1.0],
                "jaw_closing_local_axis": [0.0, 1.0, 0.0],
            },
            "gripper_geometry": {
                **_VLABENCH_GRIPPER_GEOMETRY,
                "default_downward_quat_wxyz": qx,
                "yaw90_downward_quat_wxyz": qy,
                "panda_hand_to_grip_site_transform": list(PANDA_HAND_TO_VLABENCH_EE_TRANSFORM),
            },
        }
        if bool(init_meta.get("arm_joints_unlimited_in_sim", False)):
            extra["arm_joints_unlimited_in_sim"] = True
        raw_periodic = init_meta.get("periodic_joints")
        if isinstance(raw_periodic, (list, tuple)) and any(bool(v) for v in raw_periodic):
            extra["periodic_joints"] = [bool(v) for v in raw_periodic]
            extra["joint_limits_note"] = (
                "joint_limits_rad reports +/-2*pi computational planning bounds for unlimited hinge joints "
                "marked True in periodic_joints; MuJoCo and execute() accept unwrapped joint angles."
            )
        return extra

    @property
    def periodic_joints(self) -> list[bool] | None:
        raw = getattr(self, "_init_meta", {}).get("periodic_joints")
        if isinstance(raw, (list, tuple)) and any(bool(v) for v in raw):
            return [bool(v) for v in raw]
        return None

    def task_description(self) -> str:
        return build_audited_vlabench_instruction(
            task_name=self.task_name,
            raw_language=self.task_language,
            suite=self.task_suite,
        )
