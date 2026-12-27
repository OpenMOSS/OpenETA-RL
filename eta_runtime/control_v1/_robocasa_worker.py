"""Isolated RoboCasa MuJoCo worker for control_v1.

The stationary-base PandaOmron runs at 100 Hz (five 500 Hz physics substeps).
RPC uses uint32 big-endian length-prefixed pickle frames on stdin and reserved stdout.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
import zlib
from pathlib import Path
import xml.etree.ElementTree as ET
from collections.abc import Collection as Collection, Iterable
from functools import partial
from itertools import product as product
from typing import Any

if __name__ == "__main__":
    if __package__:
        from ._owner_pid_watchdog import install_owner_pid_watchdog
    else:
        from _owner_pid_watchdog import install_owner_pid_watchdog

    install_owner_pid_watchdog()

    # Reserve binary stdout for the worker protocol before importing dependencies.
    _PROTO_OUT = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

# The worker also exposes the original fixture and spawn helpers.
if __package__:
    from .control_math import MUJOCO_CONTROL_SUBSTEPS, robocasa_base_torso_hold_ctrl
    from ._mujoco_support import arm_site_jacobian, panda_site_fk
    from ._mujoco_ik import (
        _arm_table_contacts, _read_arm_torque_limits, _solve_nullspace_ik,
        _add_wrist_calibration, _camera_geometry, _ensure_renderer, _render_rgbd, _validate_render_resolution,
    )
    from ._worker_rpc import extract_task_checker_source, recv_msg, send_msg
    from ._robocasa_fixtures import *  # noqa: F403
    from ._robocasa_fixtures import (
        _extract_stove_dial_layout,
        _install_appliance_update_fixes,
        _install_blender001_lid_xml_fix,
        _install_robocasa_mjcf_tempdir_fix,
        _refresh_blender_lid_interlock,
    )
    from ._robocasa_spawn import *  # noqa: F403
    from ._robocasa_spawn import (
        PICKPLACE_SPAWN_MAX_RESAMPLES, PICKPLACE_SPAWN_RESAMPLE_PRIME, _evaluate_pickplace_spawn,
        _should_gate_pickplace_spawn, _solve_dls_ik, _sweep_open_microwave_arc,
    )
else:
    from control_math import MUJOCO_CONTROL_SUBSTEPS, robocasa_base_torso_hold_ctrl
    from _mujoco_support import arm_site_jacobian, panda_site_fk
    from _mujoco_ik import (
        _arm_table_contacts, _read_arm_torque_limits, _solve_nullspace_ik,
        _add_wrist_calibration, _camera_geometry, _ensure_renderer, _render_rgbd, _validate_render_resolution,
    )
    from _worker_rpc import extract_task_checker_source, recv_msg, send_msg
    from _robocasa_fixtures import *  # noqa: F403
    from _robocasa_fixtures import (
        _extract_stove_dial_layout,
        _install_appliance_update_fixes,
        _install_blender001_lid_xml_fix,
        _install_robocasa_mjcf_tempdir_fix,
        _refresh_blender_lid_interlock,
    )
    from _robocasa_spawn import *  # noqa: F403
    from _robocasa_spawn import (
        PICKPLACE_SPAWN_MAX_RESAMPLES, PICKPLACE_SPAWN_RESAMPLE_PRIME, _evaluate_pickplace_spawn,
        _should_gate_pickplace_spawn, _solve_dls_ik, _sweep_open_microwave_arc,
    )

CONTROL_HZ = 100.0
CONTROL_SUBSTEPS = MUJOCO_CONTROL_SUBSTEPS
PANDA_TORQUE_LIMITS = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0], dtype=np.float64)
GRIPPER_MIN_WIDTH_M = 0.0
GRIPPER_MAX_WIDTH_M = 0.08
_CONTACT_LATCH_FIXTURE_ATTRS: dict[str, tuple[str, ...]] = {
    "StartCoffeeMachine": ("coffee_machine", "fxtr"),
    "OpenElectricKettleLid": ("electric_kettle", "kettle", "fxtr"),
    "CloseBlenderLid": ("blender", "fxtr"),
    "OpenBlenderLid": ("blender", "fxtr"),
    "OpenStandMixerHead": ("stand_mixer", "fxtr"),
    "CloseStandMixerHead": ("stand_mixer", "fxtr"),
    "PickPlaceCounterToDrawer": ("drawer", "fxtr"),
    "PickPlaceFridgeShelfToDrawer": ("fridge", "fxtr"),
    "PreheatOven": ("oven", "fxtr"),
    "SlideOvenRack": ("oven", "fxtr"),
    "SlideDishwasherRack": ("dishwasher", "fxtr"),
}


def _is_pickplace_spawn_reachable(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, ep_meta: dict[str, Any],
) -> tuple[bool, float, float]:
    return _evaluate_pickplace_spawn(env, model, data, ep_meta, _solve_dls_ik)


def _check_open_microwave_swing_arc(
    env: Any, model: mujoco.MjModel, data: mujoco.MjData, *, ee_site_id: int, joint_ids: np.ndarray,
    joint_qpos_idx: np.ndarray, joint_qvel_idx: np.ndarray, q_init: np.ndarray,
) -> tuple[bool, float]:
    solve = partial(
        _solve_dls_ik, model, ee_site_id=ee_site_id, joint_ids=joint_ids,
        joint_qpos_idx=joint_qpos_idx, joint_qvel_idx=joint_qvel_idx,
    )
    return _sweep_open_microwave_arc(
        env, model, data, solve=solve, joint_qpos_idx=joint_qpos_idx, q_init=q_init,
    )


def _body_transform(data: mujoco.MjData, body_id: int) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = data.xmat[body_id].reshape(3, 3)
    T[:3, 3] = data.xpos[body_id]
    return T


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)


def strip_robocasa_robot_only_xml(
    full_xml_str: str, *, camera_names: tuple[str, ...],
    mb_base_pos: np.ndarray | None = None, mb_base_quat_wxyz: np.ndarray | None = None,
    mb_supp_local_pos: np.ndarray | None = None, mb_supp_local_quat_wxyz: np.ndarray | None = None,
) -> str:
    """Keep the robot and cameras with the live base and torso poses baked into the XML."""
    root = ET.fromstring(full_xml_str)
    wb = root.find("worldbody")
    if wb is not None:
        for child in list(wb):
            cname = child.get("name", "")
            if child.tag == "body" and cname.startswith(("robot0", "gripper0")):
                continue
            if child.tag in ("light", "camera") and cname in camera_names:
                continue
            wb.remove(child)

        robot0_base_el = wb.find(".//body[@name='robot0_base']")
        if robot0_base_el is not None:
            robot0_base_el.set("pos", "0 0 0")
            robot0_base_el.set("quat", "1 0 0 0")

        for name, pos, quat in (
            ("mobilebase0_base", mb_base_pos, mb_base_quat_wxyz),
            ("mobilebase0_support", mb_supp_local_pos, mb_supp_local_quat_wxyz),
        ):
            body = wb.find(f".//body[@name='{name}']")
            if body is None:
                continue
            for attr, values in (("pos", pos), ("quat", quat)):
                if values is not None:
                    body.set(attr, " ".join(f"{float(v):.8g}" for v in values))
            for joint in body.findall("joint"):
                if (joint.get("name") or "").startswith("mobilebase0_joint_"):
                    body.remove(joint)

    for section_name in ("actuator", "sensor", "equality", "tendon", "contact"):
        sec = root.find(section_name)
        if sec is not None:
            for child in list(sec):
                txt = ET.tostring(child, encoding="unicode")
                if "mobilebase0" in txt or ("robot0" not in txt and "gripper0" not in txt):
                    sec.remove(child)

    asset = root.find("asset")
    if asset is not None and wb is not None:
        used = {attr: {el.get(attr) for el in wb.iter() if el.get(attr)} for attr in ("mesh", "material")}
        used["texture"] = {
            el.get("texture") for el in asset
            if el.tag == "material" and el.get("name") in used["material"] and el.get("texture")
        }
        for child in list(asset):
            if child.tag in used and child.get("name", "") not in used[child.tag]:
                asset.remove(child)

    xml_str = ET.tostring(root, encoding="unicode")
    _m = mujoco.MjModel.from_xml_string(xml_str)
    assert _m.nq == 9 and _m.nu == 9, (
        f"Robot-only MJCF leaked non-robot DoFs: nq={_m.nq}, nu={_m.nu}"
    )
    return xml_str


def _canonicalize_counter_reset_regions(regions: dict[str, Any]) -> dict[str, Any]:
    """Deterministically sort & re-number ``geom_*`` counter regions (fixes upstream ``list(set(valid_geoms))``)."""
    if not isinstance(regions, dict) or len(regions) <= 1:
        return regions

    def _sort_key(item: tuple[str, Any]) -> tuple[Any, ...]:
        _, v = item
        if not isinstance(v, dict):
            return ((), ())
        return (
            tuple(float(x) for x in (v.get("offset") or ())),
            tuple(float(x) for x in (v.get("size") or ())),
        )

    ordered = sorted(regions.items(), key=_sort_key)
    out: dict[str, Any] = {}
    geom_idx = 0
    for k, v in ordered:
        new_key = f"geom_{geom_idx}" if str(k).startswith("geom_") else str(k)
        if str(k).startswith("geom_"):
            geom_idx += 1
        if isinstance(v, dict) and "name" in v and str(k).startswith("geom_"):
            v = {**v, "name": new_key}
        out[new_key] = v
    return out


def _patch_deterministic_counter_reset_regions() -> None:
    """Idempotently wrap RoboCasa ``Counter.get_reset_regions`` for same-seed GRPO determinism."""
    try:
        from robocasa.models.fixtures.counter import Counter  # type: ignore[import-not-found]
    except Exception:
        return
    orig = getattr(Counter, "get_reset_regions", None)
    if orig is None or getattr(orig, "_eta_deterministic_wrapped", False):
        return

    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        return _canonicalize_counter_reset_regions(orig(self, *args, **kwargs))

    _wrapped._eta_deterministic_wrapped = True  # type: ignore[attr-defined]
    Counter.get_reset_regions = _wrapped  # type: ignore[method-assign]


DEFAULT_CERTIFIED_POOL_RATIO = 0.70
_SEED_POOL_CACHE: dict[str, tuple[float, dict[str, tuple[int, ...]]]] = {}


def _resolve_certified_pool_ratio() -> float:
    raw = os.environ.get("ETA_ROBOCASA_CERTIFIED_POOL_RATIO")
    if raw is None or not raw.strip():
        return DEFAULT_CERTIFIED_POOL_RATIO
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return DEFAULT_CERTIFIED_POOL_RATIO


def _load_certified_seed_pool(pool_path: Path | None = None) -> dict[str, tuple[int, ...]]:
    path = pool_path
    if path is None:
        env_p = os.environ.get("ETA_ROBOCASA_SEED_POOL_PATH", "").strip()
        path = Path(env_p) if env_p else (Path(__file__).resolve().parent / "data" / "robocasa_seed_pool.json")
    if not path.is_file():
        return {}
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    cached = _SEED_POOL_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    raw_map = payload.get("certified_seeds") if isinstance(payload, dict) else None
    parsed: dict[str, tuple[int, ...]] = {}
    if isinstance(raw_map, dict):
        for tname, seeds in raw_map.items():
            if isinstance(seeds, list):
                clean = tuple(int(s) for s in seeds if isinstance(s, (int, float)))
                if clean:
                    parsed[str(tname)] = clean
    _SEED_POOL_CACHE[key] = (mtime, parsed)
    return parsed


def _select_hybrid_seed(
    task_name: str,
    base_seed: int,
    *,
    certified_pool: dict[str, tuple[int, ...]] | None = None,
    ratio: float | None = None,
) -> tuple[int, str]:
    """Deterministically route ``base_seed`` between certified pool and fresh random."""
    eff_ratio = _resolve_certified_pool_ratio() if ratio is None else max(0.0, min(1.0, float(ratio)))
    if eff_ratio <= 0.0:
        return int(base_seed), "gate_verified_random"
    pool_map = _load_certified_seed_pool() if certified_pool is None else certified_pool
    seeds = pool_map.get(task_name)
    if not seeds:
        return int(base_seed), "gate_verified_random"
    bucket = (zlib.crc32(f"{task_name}:{int(base_seed)}".encode("utf-8")) & 0xFFFFFFFF) / float(0x100000000)
    if bucket < eff_ratio:
        idx = (zlib.crc32(f"pick:{task_name}:{int(base_seed)}".encode("utf-8")) & 0xFFFFFFFF) % len(seeds)
        return int(seeds[idx]), "certified_pool"
    return int(base_seed), "gate_verified_random"


RANDOM_SPAWN_FALLBACK_AFTER_ATTEMPTS = 4
RANDOM_SPAWN_FALLBACK_BUDGET_S = 45.0


def _create_reachable_robocasa_env(
    make_fn: Any, make_kwargs: dict[str, Any], *, base_seed: int, task_name: str,
    max_resamples: int = PICKPLACE_SPAWN_MAX_RESAMPLES,
    certified_pool: dict[str, tuple[int, ...]] | None = None,
    certified_ratio: float | None = None,
    random_fallback_after: int = RANDOM_SPAWN_FALLBACK_AFTER_ATTEMPTS,
    random_fallback_budget_s: float = RANDOM_SPAWN_FALLBACK_BUDGET_S,
) -> tuple[Any, dict[str, Any], int]:
    """Instantiate RoboCasa env with Hybrid Reset + stationary-Panda spawn reachability gating."""
    _patch_deterministic_counter_reset_regions()
    gate_spawn = _should_gate_pickplace_spawn(task_name)
    pool_map = _load_certified_seed_pool() if (gate_spawn and certified_pool is None) else (certified_pool or {})
    pool_seeds = tuple(pool_map.get(task_name) or ()) if gate_spawn else ()
    eff_seed, seed_source = (
        _select_hybrid_seed(task_name, int(base_seed), certified_pool=pool_map, ratio=certified_ratio)
        if gate_spawn
        else (int(base_seed), "raw")
    )
    max_k = int(max_resamples) if gate_spawn else 0
    last_d_sh = float("inf")
    last_ik_err = float("inf")
    t0 = time.monotonic()
    tried_seeds: set[int] = set()
    pool_cursor = (
        (zlib.crc32(f"fallback:{task_name}:{int(base_seed)}".encode("utf-8")) & 0xFFFFFFFF) % len(pool_seeds)
        if pool_seeds
        else 0
    )
    pool_used = 0
    random_failures = 0
    fallback_logged = False
    for k in range(max_k + 1):
        elapsed_s = time.monotonic() - t0
        use_pool_fallback = bool(
            pool_seeds
            and pool_used < len(pool_seeds)
            and k > 0
            and (
                (seed_source == "certified_pool")
                or random_failures >= max(1, int(random_fallback_after))
                or elapsed_s >= float(random_fallback_budget_s)
            )
        )
        if k == 0:
            trial_seed = int(eff_seed)
            trial_source = seed_source
        elif use_pool_fallback:
            picked = None
            while pool_used < len(pool_seeds):
                cand = int(pool_seeds[(pool_cursor + pool_used) % len(pool_seeds)])
                pool_used += 1
                if cand not in tried_seeds:
                    picked = cand
                    break
            if picked is not None:
                trial_seed = picked
                trial_source = "certified_pool_fallback"
                if not fallback_logged:
                    print(
                        f"[robocasa-spawn-gate] {task_name} base_seed={base_seed} falling back to certified_pool "
                        f"at k={k} (random_failures={random_failures}, elapsed={elapsed_s:.1f}s)",
                        file=sys.stderr,
                    )
                    fallback_logged = True
            else:
                trial_seed = int(base_seed) + (PICKPLACE_SPAWN_RESAMPLE_PRIME * k)
                trial_source = "gate_verified_random"
        else:
            trial_seed = int(base_seed) + (PICKPLACE_SPAWN_RESAMPLE_PRIME * k)
            trial_source = "gate_verified_random"
        tried_seeds.add(trial_seed)
        trial_kwargs = {**make_kwargs, "seed": trial_seed}
        env = make_fn(**trial_kwargs)
        env.hard_reset = False
        env.reset()
        repair_ok = True
        if str(task_name).strip().lower() == "fryingpanadjustment":
            repair_ok = _repair_frying_pan_adjustment_reset(env)
        ep_meta = env.get_ep_meta() or {}
        if not gate_spawn:
            ep_meta["seed_source"] = trial_source
            return env, ep_meta, trial_seed
        if not repair_ok:
            if trial_source == "gate_verified_random":
                random_failures += 1
            try:
                env.close()
            except Exception:
                pass
            continue

        model = env.sim.model._model
        data = env.sim.data._data
        gate_meta = ep_meta if ep_meta.get("task_name") else {**ep_meta, "task_name": task_name}
        reachable, d_sh, ik_err = _is_pickplace_spawn_reachable(env, model, data, gate_meta)
        last_d_sh, last_ik_err = d_sh, ik_err
        if reachable:
            ep_meta["seed_source"] = trial_source
            if k > 0 or trial_seed != int(base_seed):
                print(
                    f"[robocasa-spawn-gate] {task_name} base_seed={base_seed} source={trial_source} "
                    f"k={k} -> seed={trial_seed} (d_sh={d_sh:.3f}m, ik_err={ik_err:.4f}m)",
                    file=sys.stderr,
                )
            return env, ep_meta, trial_seed
        if trial_source == "gate_verified_random":
            random_failures += 1
        try:
            env.close()
        except Exception:
            pass
    raise RuntimeError(
        f"RoboCasa spawn gate exhausted {max_k + 1} seed attempts for {task_name} "
        f"(base_seed={base_seed}, last_d_sh={last_d_sh:.3f}m, last_ik_err={last_ik_err:.4f}m)"
    )


def _repair_frying_pan_adjustment_reset(env: Any) -> bool:
    """Repair upstream FryingPanAdjustment._setup_scene() running before object placement."""
    from collections.abc import Mapping

    stove = getattr(env, "stove", None)
    check_loc = getattr(env, "_check_obj_location_on_stove", None)
    burner_sites = getattr(stove, "burner_sites", None)
    if (
        stove is None
        or not callable(check_loc)
        or not isinstance(burner_sites, Mapping)
        or not all(v is None or callable(getattr(v, "get", None)) for v in burner_sites.values())
    ):
        env.start_loc = None
        return False
    sim = getattr(env, "sim", None)
    if sim is not None and callable(getattr(sim, "forward", None)):
        sim.forward()
    pan_loc = check_loc("obj")
    get_knobs = getattr(stove, "get_knobs_state", None)
    knobs_state = get_knobs(env=env) if callable(get_knobs) else None
    valid_knobs = list(knobs_state.keys()) if isinstance(knobs_state, Mapping) else []
    if not pan_loc or pan_loc not in valid_knobs or burner_sites.get(pan_loc) is None:
        env.start_loc = None
        return False
    env.start_loc = pan_loc
    rng = getattr(env, "rng", None)
    if rng is None:
        rng = np.random.default_rng(0)
    set_knob = getattr(stove, "set_knob_state", None)
    if callable(set_knob):
        for knob in valid_knobs:
            set_knob(
                mode="on" if knob == pan_loc else "off",
                knob=knob,
                env=env,
                rng=rng,
            )
    if sim is not None and callable(getattr(sim, "forward", None)):
        sim.forward()
    update_state = getattr(stove, "update_state", None)
    if callable(update_state):
        update_state(env)
    return True


def _append_toaster_oven_rack_level(task_language: str, env: Any, task_name: str) -> str:
    """Append explicit target rack/tray level when RoboCasa's verifier checks a specific rack_level."""
    chosen_rec = getattr(env, "chosen_toaster_receptacle", None)
    if isinstance(chosen_rec, str) and chosen_rec.strip():
        rec_name = chosen_rec.strip()
        oven = getattr(env, "toaster_oven", None)
        multi_fn = getattr(oven, "has_multiple_rack_levels", None)
        if callable(multi_fn) and not bool(multi_fn()):
            lvl_label = "only"
        else:
            lvl_label = "top" if rec_name.endswith("1") else "bottom"
        return f"{task_language} Target toaster oven receptacle: {rec_name} ({lvl_label} level)."
    if hasattr(env, "rack_level") and task_name in (
        "PickPlaceCounterToOven",
        "PickPlaceCounterToToasterOven",
    ):
        lvl = int(getattr(env, "rack_level", 0))
        lvl_label = "top" if lvl == 1 else "bottom"
        return f"{task_language} Target rack level: {lvl} ({lvl_label} level)."
    return task_language


class _RoboCasaSimSession:
    def __init__(
        self, *, task_name: str, seed: int, render_offscreen: bool,
        image_width: int, image_height: int, camera_names: tuple[str, ...] | None,
        layout_ids: list[int] | None = None, style_ids: list[int] | None = None,
    ) -> None:
        import robocasa  # noqa: F401  # registers RoboCasa kitchen environments
        _install_robocasa_mjcf_tempdir_fix()
        _install_blender001_lid_xml_fix()
        import robosuite
        from robosuite.controllers import load_composite_controller_config
        from robosuite.environments.base import REGISTERED_ENVS

        if task_name not in REGISTERED_ENVS:
            rc_sample = sorted(
                k for k, v in REGISTERED_ENVS.items() if "robocasa" in getattr(v, "__module__", "")
            )[:25]
            raise ValueError(f"Unknown RoboCasa task {task_name!r}; sample registered tasks={rc_sample}")

        self.task_name = str(task_name)
        self.seed = int(seed)
        self.render_offscreen = bool(render_offscreen)
        self.image_width = int(image_width)
        self.image_height = int(image_height)

        np.random.seed(self.seed)
        controller_configs = load_composite_controller_config(robot="PandaOmron")
        make_kwargs: dict[str, Any] = {
            "env_name": self.task_name,
            "robots": "PandaOmron",
            "controller_configs": controller_configs,
            "seed": self.seed,
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": False,
            "use_object_obs": True,
            "control_freq": 20,
            "horizon": 10000,
            "ignore_done": True,
            "generative_textures": False,
            "randomize_cameras": False,
        }
        if layout_ids is not None:
            make_kwargs["layout_ids"] = list(layout_ids)
        if style_ids is not None:
            make_kwargs["style_ids"] = list(style_ids)

        self._env, ep_meta, self.effective_seed = _create_reachable_robocasa_env(
            robosuite.make, make_kwargs, base_seed=self.seed, task_name=self.task_name,
        )
        self._toaster_ovens, self._toasters = _install_appliance_update_fixes(self._env)
        self.model: mujoco.MjModel = self._env.sim.model._model
        self.data: mujoco.MjData = self._env.sim.data._data

        raw_lang = str(ep_meta.get("lang") or f"Complete the {self.task_name} kitchen task.")
        self.raw_task_language = raw_lang.strip()
        self.task_language = _append_toaster_oven_rack_level(
            raw_lang,
            self._env,
            self.task_name,
        )
        should_pull = ep_meta.get("should_pull")
        if should_pull is None and hasattr(self._env, "should_pull"):
            should_pull = getattr(self._env, "should_pull")
        self.slide_direction: str | None = (
            ("out" if bool(should_pull) else "in") if should_pull is not None else None
        )
        self.layout_id = ep_meta.get("layout_id")
        self.style_id = ep_meta.get("style_id")
        self.robot = self._env.robots[0]

        avail_cams = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_CAMERA, i)
            for i in range(self.model.ncam)
        ]
        if camera_names is not None:
            self.camera_names = tuple(c for c in camera_names if c in avail_cams)
        else:
            preferred = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
            selected = [c for c in preferred if c in avail_cams]
            if not selected:
                selected = [c for c in ("robot0_frontview", "robot0_agentview_center") if c in avail_cams]
            self.camera_names = tuple(selected)

        lookup = partial(mujoco.mj_name2id, self.model)

        def ids(kind: mujoco.mjtObj, names: Iterable[str]) -> np.ndarray:
            return np.array([lookup(kind, name) for name in names], dtype=int)

        self._joint_names = list(self.robot.robot_model.arm_joints)
        self.joint_ids = ids(mujoco.mjtObj.mjOBJ_JOINT, self._joint_names)
        self.joint_qpos_idx = self.model.jnt_qposadr[self.joint_ids].astype(int)
        self.joint_qvel_idx = self.model.jnt_dofadr[self.joint_ids].astype(int)
        self.actuator_idx = ids(mujoco.mjtObj.mjOBJ_ACTUATOR, (f"robot0_torq_j{i}" for i in range(1, 8)))
        self.torque_limits = _read_arm_torque_limits(self.model, self.actuator_idx, PANDA_TORQUE_LIMITS)

        grip = "gripper0_right"
        grip_jids = ids(mujoco.mjtObj.mjOBJ_JOINT, self.robot.gripper["right"].joints)
        self.gripper_qpos_idx = self.model.jnt_qposadr[grip_jids].astype(int)
        self.gripper_qvel_idx = self.model.jnt_dofadr[grip_jids].astype(int)
        self.gripper_actuator_idx = ids(
            mujoco.mjtObj.mjOBJ_ACTUATOR, (f"{grip}_gripper_finger_joint{i}" for i in (1, 2)),
        )

        # Stationary hold for the PandaOmron mobile base and torso slide.
        axes = ("forward", "side", "yaw")
        base_jids = ids(mujoco.mjtObj.mjOBJ_JOINT, (f"mobilebase0_joint_mobile_{axis}" for axis in axes))
        self._base_vel_qpos_idx = self.model.jnt_qposadr[base_jids].astype(int)
        self._base_vel_act_idx = ids(
            mujoco.mjtObj.mjOBJ_ACTUATOR, (f"mobilebase0_actuator_mobile_{axis}" for axis in axes),
        )
        self._base_ctrl_low = self.model.actuator_ctrlrange[self._base_vel_act_idx, 0].copy()
        self._base_ctrl_high = self.model.actuator_ctrlrange[self._base_vel_act_idx, 1].copy()
        torso_jid = lookup(mujoco.mjtObj.mjOBJ_JOINT, "mobilebase0_joint_torso_height")
        self._torso_qpos_idx = int(self.model.jnt_qposadr[torso_jid])
        self._torso_qvel_idx = int(self.model.jnt_dofadr[torso_jid])
        self._torso_act_idx = int(lookup(mujoco.mjtObj.mjOBJ_ACTUATOR, "mobilebase0_actuator_torso_height"))
        self.ee_site_id = lookup(mujoco.mjtObj.mjOBJ_SITE, f"{grip}_grip_site")
        self.ft_site_id = lookup(mujoco.mjtObj.mjOBJ_SITE, f"{grip}_ft_frame")
        self.base_body_name = "robot0_link0"
        self.base_body_id = lookup(mujoco.mjtObj.mjOBJ_BODY, self.base_body_name)
        self._force_sensor_id = lookup(mujoco.mjtObj.mjOBJ_SENSOR, f"{grip}_force_ee")
        self._torque_sensor_id = lookup(mujoco.mjtObj.mjOBJ_SENSOR, f"{grip}_torque_ee")
        self._force_adr, self._torque_adr = (
            int(self.model.sensor_adr[sid]) if sid >= 0 else -1
            for sid in (self._force_sensor_id, self._torque_sensor_id)
        )

        # Upper-arm link geoms (link1..link4) vs countertop/table geoms for severe crash detection.
        self._upper_arm_geom_ids: list[int] = []
        self._table_geom_ids: list[int] = []
        for gid in range(self.model.ngeom):
            gname = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            bname = (
                mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])
                )
                or ""
            )
            is_coll = int(self.model.geom_contype[gid]) != 0 or int(self.model.geom_conaffinity[gid]) != 0
            if not is_coll:
                continue
            if any(bname == f"robot0_link{k}" for k in (1, 2, 3, 4)):
                self._upper_arm_geom_ids.append(gid)
            elif "counter" in gname or "counter" in bname.lower() or "table" in gname or "table" in bname.lower():
                self._table_geom_ids.append(gid)

        self._gripper_target_width_m = GRIPPER_MAX_WIDTH_M
        self._apply_gripper_ctrl()
        mujoco.mj_forward(self.model, self.data)

        self._base_q_init = self.data.qpos[self._base_vel_qpos_idx].copy()
        self._torso_q_init = float(self.data.qpos[self._torso_qpos_idx])
        self.q_home = self.data.qpos[self.joint_qpos_idx].copy()

        # Gentle 10-control-step settle holding home arm posture + stationary base/torso.
        for _ in range(10):
            q_cur = self.data.qpos[self.joint_qpos_idx]
            dq_cur = self.data.qvel[self.joint_qvel_idx]
            tau_hold = (
                120.0 * (self.q_home - q_cur)
                - 20.0 * dq_cur
                + self.data.qfrc_bias[self.joint_qvel_idx]
            )
            clipped = np.clip(tau_hold, -self.torque_limits, self.torque_limits)
            for _ in range(CONTROL_SUBSTEPS):
                self.data.ctrl[self.actuator_idx] = clipped
                self._apply_gripper_ctrl()
                self._apply_base_hold()
                mujoco.mj_step(self.model, self.data)

        # Keep RoboCasa fixture state latches synchronized after post-reset settle.
        self._env.update_state()

        self.q_home = self.data.qpos[self.joint_qpos_idx].copy()
        self._base_q_init = self.data.qpos[self._base_vel_qpos_idx].copy()
        self._torso_q_init = float(self.data.qpos[self._torso_qpos_idx])
        self._calibrate_ft_tare()
        self._t0 = float(self.data.time)
        self.control_step = 0
        self.sim_time_s = 0.0
        self._filtered_force = np.zeros(3, dtype=np.float64)
        self._filtered_torque = np.zeros(3, dtype=np.float64)
        self._renderer: mujoco.Renderer | None = None
        self._renderer_size: tuple[int, int] | None = None

    def _apply_gripper_ctrl(self) -> None:
        half = 0.5 * self._gripper_target_width_m
        self.data.ctrl[self.gripper_actuator_idx[0]] = +half
        self.data.ctrl[self.gripper_actuator_idx[1]] = -half

    def _apply_base_hold(self) -> None:
        base_ctrl, torso_ctrl = robocasa_base_torso_hold_ctrl(
            self._base_q_init,
            self.data.qpos[self._base_vel_qpos_idx],
            self._base_ctrl_low,
            self._base_ctrl_high,
            self._torso_q_init,
            float(self.data.qpos[self._torso_qpos_idx]),
            float(self.data.qvel[self._torso_qvel_idx]),
            float(self.data.qfrc_bias[self._torso_qvel_idx]),
        )
        self.data.ctrl[self._base_vel_act_idx] = base_ctrl
        self.data.ctrl[self._torso_act_idx] = torso_ctrl

    def set_gripper_width(self, width_m: float) -> float:
        w = float(np.clip(width_m, GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M))
        self._gripper_target_width_m = w
        self._apply_gripper_ctrl()
        return w

    def gripper_width_m(self) -> float:
        q_g = self.data.qpos[self.gripper_qpos_idx]
        return float(max(0.0, q_g[0] - q_g[1]))

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = self.data.site_xpos[self.ee_site_id].copy()
        R = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        quat_wxyz = _mat_to_quat_wxyz(R)
        return pos, R, quat_wxyz

    ee_jacobian = arm_site_jacobian

    def mass_matrix(self) -> np.ndarray:
        M_full = np.zeros((self.model.nv, self.model.nv), dtype=np.float64)
        if hasattr(self.data, "qM"):
            mujoco.mj_fullM(self.model, M_full, self.data.qM)
        else:
            mujoco.mj_fullM(self.model, self.data, M_full)
        return M_full[np.ix_(self.joint_qvel_idx, self.joint_qvel_idx)].copy()

    def gravity_coriolis(self) -> np.ndarray:
        return self.data.qfrc_bias[self.joint_qvel_idx].copy()

    def _calibrate_ft_tare(self) -> None:
        """Record world-frame static gravity-only FT bias (contacts disabled)."""
        try:
            from ._mujoco_support import calibrate_ft_tare_world
        except ImportError:
            from _mujoco_support import calibrate_ft_tare_world
        self._ee_force_bias_world, self._ee_torque_bias_world = calibrate_ft_tare_world(
            self.model, self.data, force_adr=self._force_adr, torque_adr=self._torque_adr,
            ft_site_id=self.ft_site_id, joint_qvel_idx=self.joint_qvel_idx,
            actuator_idx=getattr(self, "actuator_idx", None),
        )

    def _read_wrench_world(self) -> tuple[np.ndarray, np.ndarray]:
        f_local = self.data.sensordata[self._force_adr : self._force_adr + 3].copy()
        t_local = self.data.sensordata[self._torque_adr : self._torque_adr + 3].copy()
        R_ft = self.data.site_xmat[self.ft_site_id].reshape(3, 3)
        return -(R_ft @ f_local), -(R_ft @ t_local)

    def measured_wrench_world(self) -> tuple[np.ndarray, np.ndarray]:
        if self._force_adr < 0 or self._torque_adr < 0:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        force, torque = self._read_wrench_world()
        f_bias = getattr(self, "_ee_force_bias_world", np.zeros(3, dtype=np.float64))
        t_bias = getattr(self, "_ee_torque_bias_world", np.zeros(3, dtype=np.float64))
        return force - f_bias, torque - t_bias

    def _compute_contacts(self) -> dict[str, Any]:
        return _arm_table_contacts(self.model, self.data, self._upper_arm_geom_ids, self._table_geom_ids)

    def dynamics_snapshot(self) -> dict[str, Any]:
        ee_pos, ee_R, ee_quat = self.ee_pose()
        f_raw, t_raw = self.measured_wrench_world()
        f_filt, t_filt = (
            (self._filtered_force.copy(), self._filtered_torque.copy())
            if self.control_step > 0
            else (f_raw.copy(), t_raw.copy())
        )
        return {
            "control_step": self.control_step,
            "sim_time_s": self.sim_time_s,
            "q": self.data.qpos[self.joint_qpos_idx].tolist(),
            "dq": self.data.qvel[self.joint_qvel_idx].tolist(),
            "ee_pos": ee_pos.tolist(),
            "ee_R": ee_R.tolist(),
            "ee_quat_wxyz": ee_quat.tolist(),
            "J": self.ee_jacobian().tolist(),
            "M": self.mass_matrix().tolist(),
            "bias": self.gravity_coriolis().tolist(),
            "wrench_f": f_raw.tolist(),
            "wrench_t": t_raw.tolist(),
            "filtered_wrench_f": f_filt.tolist(),
            "filtered_wrench_t": t_filt.tolist(),
            "gripper_width_m": self.gripper_width_m(),
            "gripper_pad_offset_m": (
                float(-0.5 * float(np.sum(self.data.qpos[self.gripper_qpos_idx])))
                if hasattr(self, "gripper_qpos_idx")
                else 0.0
            ),
            "gripper_target_width_m": self._gripper_target_width_m,
            "finger_qpos": (
                self.data.qpos[self.gripper_qpos_idx].tolist()
                if hasattr(self, "gripper_qpos_idx")
                else []
            ),
            "finger_qvel": (
                self.data.qvel[self.gripper_qvel_idx].tolist()
                if hasattr(self, "gripper_qvel_idx")
                else []
            ),
            "actuator_force": self.data.actuator_force[self.actuator_idx].tolist(),
            "task_success": self._check_task_success(),
        }

    def _check_task_success(self) -> bool:
        if str(getattr(self, "task_name", "") or "") == "TurnOnBlender":
            bl_ref = getattr(self._env, "blender", None) or getattr(self._env, "fxtr", None)
            _refresh_blender_lid_interlock(self._env, bl_ref)
        return bool(self._env._check_success())

    def step_torque(self, cmd_torque: list[float] | np.ndarray) -> dict[str, Any]:
        cmd = np.asarray(cmd_torque, dtype=np.float64).reshape(7)
        clipped = np.clip(cmd, -self.torque_limits, self.torque_limits)
        sat_ratio = float(np.max(np.abs(clipped) / self.torque_limits))

        wrench_f_sum = np.zeros(3)
        wrench_t_sum = np.zeros(3)
        for _ in range(CONTROL_SUBSTEPS):
            self.data.ctrl[self.actuator_idx] = clipped
            self._apply_gripper_ctrl()
            self._apply_base_hold()
            mujoco.mj_step(self.model, self.data)
            f_w, t_w = self.measured_wrench_world()
            wrench_f_sum += f_w
            wrench_t_sum += t_w

        self.control_step += 1
        self.sim_time_s = float(self.data.time) - self._t0

        # Direct MuJoCo stepping bypasses Kitchen._post_action(). Keep timers and release
        # evaluation on the native 20 Hz stride, and sample transient inputs at 100 Hz.
        if self.control_step % self._fixture_update_stride() == 0:
            task_name = str(getattr(self, "task_name", "") or "")
            bl_ref = (
                (getattr(self._env, "blender", None) or getattr(self._env, "fxtr", None))
                if task_name == "TurnOnBlender"
                else None
            )
            was_blender_on = bool(getattr(bl_ref, "_turned_on", False)) if bl_ref is not None else False
            qpos_before = self.data.qpos.copy()
            self._env.update_state()
            if (
                was_blender_on
                and bl_ref is not None
                and bool(getattr(bl_ref, "_lid_on_blender", True))
            ):
                # Prevent 20 Hz rigid-contact chatter from randomly double-toggling TurnOnBlender OFF
                # (zero visual ON indicator in sim), while preserving the lid-off safety interlock.
                bl_ref._turned_on = True
            if not np.array_equal(self.data.qpos, qpos_before):
                mujoco.mj_forward(self.model, self.data)
        else:
            if (st := getattr(self._env, "stove", None)) is not None:
                st.update_state(self._env)

            for fx in getattr(self, "_toaster_ovens", ()):
                joint_names = self._env.sim.model.joint_names
                # The door catch and countdown depend on the native update cadence.
                for jn in fx._joint_infos:
                    full_key = jn.removesuffix("_joint")
                    key = full_key.removeprefix(fx.naming_prefix)
                    if key.startswith(("rack", "tray")) and jn in joint_names:
                        cache = fx._rack if key.startswith("rack") else fx._tray
                        cache[key] = cache[full_key] = fx.get_joint_state(self._env, [jn])[jn]
                for control in ("time", "temperature"):
                    if (jn := fx._joint_names.get(control)) in joint_names:
                        setattr(fx, f"_{control}", fx.get_joint_state(self._env, [jn])[jn])

            for fx in getattr(self, "_toasters", ()):
                for sp in fx._slot_pairs:
                    jn = fx._joint_names.get(f"lever_{sp}")
                    if not jn or jn not in self._env.sim.model.joint_names:
                        continue
                    lev_val = float(np.clip(fx.get_joint_state(self._env, [jn])[jn], 0.0, 1.0))
                    fx._state[sp]["lever"] = lev_val
                    if lev_val <= 0.70:
                        fx._cooldown[sp] = 0
                    if lev_val >= 0.90 and not fx._turned_on[sp] and fx._cooldown[sp] == 0:
                        fx._turned_on[sp] = True
                        qpos_before = self.data.qpos.copy()
                        fx.set_lever(self._env, sp, 1.0)
                        if not np.array_equal(self.data.qpos, qpos_before):
                            mujoco.mj_forward(self.model, self.data)

            task_name = str(getattr(self, "task_name", "") or "")
            if task_name in ("TurnOnMicrowave", "TurnOffMicrowave"):
                if (mw := getattr(self._env, "microwave", None)) is not None:
                    qpos_before = self.data.qpos.copy()
                    mw.update_state(self._env)
                    if not np.array_equal(self.data.qpos, qpos_before):
                        mujoco.mj_forward(self.model, self.data)
            elif task_name == "TurnOnBlender":
                bl = getattr(self._env, "blender", None) or getattr(self._env, "fxtr", None)
                _refresh_blender_lid_interlock(self._env, bl)
                robots = getattr(self._env, "robots", None)
                if (
                    bl is not None
                    and not getattr(bl, "_turned_on", False)
                    and robots
                    and self._env.check_contact(
                        robots[0].gripper["right"], f"{bl.name}_power_button_main"
                    )
                ):
                    bl._button_contact_prev_timestep = True
            elif task_name in ("TurnOnElectricKettle", "CloseElectricKettleLid"):
                fx = getattr(self._env, "electric_kettle", None)
                if isinstance(getattr(fx, "_joint_names", None), dict):
                    if task_name == "CloseElectricKettleLid":
                        lid_jn = fx._joint_names["lid"]
                        fx._lid = float(np.clip(fx.get_joint_state(self._env, [lid_jn])[lid_jn], 0.0, 1.0))
                    else:
                        sw_jn = fx._joint_names["switch"]
                        fx._switch = sw = float(np.clip(fx.get_joint_state(self._env, [sw_jn])[sw_jn], 0.0, 1.0))
                        if sw >= 0.95 and not getattr(fx, "_turned_on", False):
                            fx._turned_on = True
                            fx.set_joint_state(env=self._env, min=1.0, max=1.0, joint_names=[sw_jn])
                            mujoco.mj_forward(self.model, self.data)
            elif task_name in _CONTACT_LATCH_FIXTURE_ATTRS:
                for attr in _CONTACT_LATCH_FIXTURE_ATTRS[task_name]:
                    fx = getattr(self._env, attr, None)
                    upd = getattr(fx, "update_state", None)
                    if callable(upd):
                        qpos_before = self.data.qpos.copy()
                        upd(self._env)
                        if not np.array_equal(self.data.qpos, qpos_before):
                            mujoco.mj_forward(self.model, self.data)
                        break

        raw_f = wrench_f_sum / CONTROL_SUBSTEPS
        raw_t = wrench_t_sum / CONTROL_SUBSTEPS
        alpha_ft = 0.35
        self._filtered_force = (1.0 - alpha_ft) * self._filtered_force + alpha_ft * raw_f
        self._filtered_torque = (1.0 - alpha_ft) * self._filtered_torque + alpha_ft * raw_t
        wrench_f = self._filtered_force.copy()
        wrench_t = self._filtered_torque.copy()
        force_norm = float(np.linalg.norm(wrench_f))

        contacts = self._compute_contacts()
        snap = self.dynamics_snapshot()
        J = np.asarray(snap["J"], dtype=np.float64)
        dq = np.asarray(snap["dq"], dtype=np.float64)
        ee_vel = (J @ dq).tolist()
        qfrc_act = self.data.qfrc_actuator[self.joint_qvel_idx].tolist()

        step_out = {
            "step": self.control_step,
            "sim_time_s": self.sim_time_s,
            "q": snap["q"],
            "dq": snap["dq"],
            "ee_pos": snap["ee_pos"],
            "ee_quat_wxyz": snap["ee_quat_wxyz"],
            "ee_vel": ee_vel,
            "cmd_torque": cmd.tolist(),
            "applied_torque": clipped.tolist(),
            "qfrc_actuator": qfrc_act,
            "actuator_force": snap["actuator_force"],
            "wrench_world": np.concatenate([wrench_f, wrench_t]).tolist(),
            "force_norm_n": force_norm,
            "torque_sat_ratio": sat_ratio,
            "contacts": contacts,
            "newly_wiped": 0,
            "wiped_count": 0,
            "total_markers": 0,
            "gripper_width_m": snap["gripper_width_m"],
            "task_success": snap["task_success"],
        }
        return {"step_out": step_out, "snap": snap}

    def base_to_world(self) -> np.ndarray:
        return _body_transform(self.data, self.base_body_id)

    def camera_calibration(self, camera_name: str, *, resolution: tuple[int, int] | None = None) -> dict[str, Any]:
        T_c2w, cal = _camera_geometry(self, camera_name, resolution, include_mount=True)
        parent_body = cal["mounted_on"]
        if "hand" in parent_body or "gripper" in parent_body:
            _add_wrist_calibration(self, T_c2w, cal)
        return cal

    def render_cameras(
        self, camera_names: tuple[str, ...] | list[str] | None = None,
        *, resolution: tuple[int, int] | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        resolution = _validate_render_resolution(resolution)
        names = self.camera_names if camera_names is None else camera_names
        cal_kwargs = {"resolution": resolution} if resolution is not None else {}
        if not self.render_offscreen:
            return {}, {c: self.camera_calibration(c, **cal_kwargs) for c in names}
        if (sk := getattr(self._env, "sink", None)) is not None:
            sk.update_state(self._env)
            if self.task_name == "AdjustWaterTemperature":
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{sk.naming_prefix}water")
                if sid >= 0:
                    temp = sk.get_handle_state(self._env)["water_temp"]
                    # Preserve the native water site's flow-dependent radius and alpha.
                    self.model.site_rgba[sid, :3] = (0.10, 0.35, 1.0) if temp <= 0.40 else (
                        (1.0, 0.10, 0.04) if temp >= 0.60 else (1.0, 0.75, 0.12)
                    )
        target_res = resolution or (self.image_width, self.image_height)
        renderer = _ensure_renderer(self, target_res)
        vopt_rgb = mujoco.MjvOption()
        vopt_rgb.geomgroup[0] = 0
        vopt_depth = mujoco.MjvOption()
        vopt_depth.geomgroup[0] = 0
        vopt_depth.sitegroup[:] = 0
        prev_hist: dict[str, list[np.ndarray]] = getattr(self, "_rgb_history_by_cam", {})
        if not isinstance(prev_hist, dict):
            prev_hist = {}
        self._rgb_history_by_cam = prev_hist
        _CH_PERMS = ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))

        def _thumb_i16(im: np.ndarray) -> np.ndarray:
            sh = 8 if im.shape[0] >= 16 else 1
            sw = 8 if im.shape[1] >= 16 else 1
            return im[::sh, ::sw].astype(np.int16)

        def _validate_frame(cam_name: str, rgb: np.ndarray, depth_m: np.ndarray, cur_rgb: dict[str, np.ndarray]) -> None:
            if rgb.size > 0 and int(rgb.max()) == 0:
                raise RuntimeError(
                    f"robocasa_corrupt_render_context: camera={cam_name!r} returned all-black RGB"
                )
            if depth_m.size > 0:
                valid_depth_frac = float(
                    (np.isfinite(depth_m) & (depth_m > 0.001) & (depth_m < 100.0)).mean()
                )
                if valid_depth_frac < 0.05:
                    raise RuntimeError(
                        f"robocasa_corrupt_render_context: camera={cam_name!r} returned invalid depth "
                        f"(valid_frac={valid_depth_frac:.4f})"
                    )
                if valid_depth_frac <= 0.30 and rgb.shape[0] > 1 and rgb.shape[1] > 1:
                    pixels = rgb.astype(np.int16)
                    # Average both axes to catch striped as well as two-dimensional noise.
                    mean_gradient = sum(np.abs(np.diff(pixels, axis=axis)).mean() for axis in (0, 1)) / 2
                    if mean_gradient >= 35.0:
                        raise RuntimeError(
                            f"robocasa_corrupt_render_context: camera={cam_name!r} returned patterned RGB noise "
                            f"(valid_depth_frac={valid_depth_frac:.4f}, mean_rgb_gradient={mean_gradient:.1f})"
                        )
            if rgb.ndim == 3 and rgb.shape[0] > 1 and rgb.shape[1] > 1 and rgb.shape[2] == 3:
                rgb_i16 = _thumb_i16(rgb)
                flipped_i16 = _thumb_i16(rgb[::-1])
                non_flat = float(rgb_i16.std(axis=(0, 1)).max()) >= 2.0
                refs = [(c, im) for c, im in cur_rgb.items()] + [
                    (c, im) for c, hist in prev_hist.items() for im in hist
                ]
                for other_cam, other_i16 in refs:
                    if other_i16.shape != rgb_i16.shape:
                        continue
                    raw_mad = float(np.abs(rgb_i16 - other_i16).mean())
                    if other_cam != cam_name and non_flat and raw_mad < 1.0:
                        raise RuntimeError(
                            f"robocasa_corrupt_render_context: camera={cam_name!r} duplicated frame from {other_cam!r}"
                        )
                    if raw_mad >= 5.0:
                        if float(np.abs(flipped_i16 - other_i16).mean()) < 1.0:
                            raise RuntimeError(
                                f"robocasa_corrupt_render_context: camera={cam_name!r} returned flipped stale frame from {other_cam!r}"
                            )
                        for perm in _CH_PERMS:
                            if (
                                float(np.abs(rgb_i16[:, :, perm] - other_i16).mean()) < 1.0
                                or float(np.abs(flipped_i16[:, :, perm] - other_i16).mean()) < 1.0
                            ):
                                raise RuntimeError(
                                    f"robocasa_corrupt_render_context: camera={cam_name!r} returned channel-permuted frame from {other_cam!r}"
                                )

        for render_attempt in (0, 1):
            out: dict[str, dict[str, Any]] = {}
            cals: dict[str, dict[str, Any]] = {}
            cur_rgb: dict[str, np.ndarray] = {}
            try:
                for name in names:
                    rgb, depth_m = _render_rgbd(self, renderer, name, vopt_rgb, vopt_depth)
                    _validate_frame(name, rgb, depth_m, cur_rgb)
                    cur_rgb[name] = _thumb_i16(rgb)
                    out[name] = {
                        "rgb_shape": list(rgb.shape),
                        "rgb_bytes": rgb.tobytes(),
                        "depth_shape": list(depth_m.shape),
                        "depth_bytes": depth_m.tobytes(),
                    }
                    cals[name] = self.camera_calibration(name, **cal_kwargs)
                break
            except RuntimeError as first_err:
                if render_attempt >= 1 or self.model is None:
                    raise
                try:
                    renderer.close()
                except Exception:
                    pass
                self._renderer = None
                self._renderer_size = None
                try:
                    renderer = _ensure_renderer(self, target_res)
                    refreshed_full = {
                        c: _render_rgbd(self, renderer, c, vopt_rgb, vopt_depth)[0]
                        for c in list(prev_hist) if c not in names
                    }
                    prev_hist.clear()
                    prev_hist.update({c: [_thumb_i16(im)] for c, im in refreshed_full.items()})
                except Exception:
                    raise first_err from None
        for c, im in cur_rgb.items():
            hist = prev_hist.setdefault(c, [])
            hist.append(im)
            if len(hist) > 4:
                del hist[:-4]
        return out, cals

    def export_robot_only_xml(self) -> str:
        """Strip ALL kitchen scene bodies/fixtures/objects/meshes and mobile-base DoFs."""
        full_xml_str = self._env.sim.model.get_xml()
        body_id = partial(mujoco.mj_name2id, self.model, mujoco.mjtObj.mjOBJ_BODY)
        mb_base_id, mb_fixed_id, mb_supp_id = map(
            body_id, ("mobilebase0_base", "mobilebase0_fixed_support", "mobilebase0_support"),
        )
        base_pose = _body_transform(self.data, mb_base_id) if mb_base_id >= 0 else None
        support_pose = None
        if mb_fixed_id >= 0 and mb_supp_id >= 0:
            support_pose = np.linalg.inv(_body_transform(self.data, mb_fixed_id)) @ _body_transform(
                self.data, mb_supp_id
            )

        def pose_args(pose: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray | None]:
            return (None, None) if pose is None else (pose[:3, 3], _mat_to_quat_wxyz(pose[:3, :3]))

        mb_base_pos, mb_base_quat = pose_args(base_pose)
        mb_supp_local_pos, mb_supp_local_quat = pose_args(support_pose)
        return strip_robocasa_robot_only_xml(
            full_xml_str,
            camera_names=self.camera_names,
            mb_base_pos=mb_base_pos,
            mb_base_quat_wxyz=mb_base_quat,
            mb_supp_local_pos=mb_supp_local_pos,
            mb_supp_local_quat_wxyz=mb_supp_local_quat,
        )

    def _fixture_update_stride(self) -> int:
        return max(1, round(CONTROL_HZ / float(getattr(self._env, "control_freq", 20) or 20)))

    def init_metadata(self) -> dict[str, Any]:
        if __package__:
            from ._mujoco_support import extract_static_support_cuboids_world
        else:
            from _mujoco_support import extract_static_support_cuboids_world

        self._robot_only_xml = self.export_robot_only_xml()
        self._ik_model: mujoco.MjModel | None = None
        self._ik_ee_site_id: int = -1
        return {
            "task_name": self.task_name,
            "task_language": self.task_language,
            "raw_task_language": self.raw_task_language,
            "stove_dial_layout": _extract_stove_dial_layout(
                self._env, self.model, self.data, self.task_name
            ),
            "slide_direction": self.slide_direction,
            "layout_id": self.layout_id,
            "style_id": self.style_id,
            "camera_names": self.camera_names,
            "q_home": self.q_home.tolist(),
            "base_body": self.base_body_name,
            "base_to_world": self.base_to_world().tolist(),
            "joint_names": self._joint_names,
            "joint_limits_rad": self.model.jnt_range[self.joint_ids].tolist(),
            "torque_limits_nm": self.torque_limits.tolist(),
            "fixture_update_state_stride_control_steps": self._fixture_update_stride(),
            "fixture_update_state_hz": round(CONTROL_HZ / float(self._fixture_update_stride()), 4),
            "cameras": {c: self.camera_calibration(c) for c in self.camera_names},
            "robot_only_xml": self._robot_only_xml,
            "static_support_cuboids_world": extract_static_support_cuboids_world(
                self.model, self.data, base_body_id=int(self.base_body_id),
            ),
            "task_checker_source": extract_task_checker_source(
                getattr(self._env, "_check_success", None), obj=self._env
            ),
            "snap": self.dynamics_snapshot(),
        }

    def _ensure_ik_model(self) -> None:
        if self._ik_model is None:
            self._ik_model = mujoco.MjModel.from_xml_string(self._robot_only_xml)
            self._ik_ee_site_id = int(
                mujoco.mj_name2id(self._ik_model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
            )

    solve_ik = _solve_nullspace_ik

    compute_fk = panda_site_fk

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
            self._renderer_size = None
        try:
            self._env.close()
        except Exception:
            pass


def main() -> None:
    stdin = sys.stdin.buffer
    session: _RoboCasaSimSession | None = None
    try:
        while True:
            req = recv_msg(stdin)
            if req is None:
                break
            op = req.get("op")
            try:
                if op == "init":
                    session = _RoboCasaSimSession(
                        task_name=str(req["task_name"]),
                        seed=int(req["seed"]),
                        render_offscreen=bool(req.get("render_offscreen", True)),
                        image_width=int(req.get("image_width", 320)),
                        image_height=int(req.get("image_height", 240)),
                        camera_names=req.get("camera_names"),
                        layout_ids=req.get("layout_ids"),
                        style_ids=req.get("style_ids"),
                    )
                    result = session.init_metadata()
                elif op == "step_torque":
                    assert session is not None
                    if req.get("gripper_width_m") is not None and hasattr(session, "set_gripper_width"):
                        session.set_gripper_width(float(req["gripper_width_m"]))
                    result = session.step_torque(req["cmd_torque"])
                elif op == "set_gripper_width":
                    assert session is not None
                    w = session.set_gripper_width(float(req["width_m"]))
                    result = {"width_m": w, "snap": session.dynamics_snapshot()}
                elif op == "render_cameras":
                    assert session is not None
                    frames, cals = session.render_cameras(req["names"], resolution=req.get("resolution"))
                    result = {"frames": frames, "cals": cals}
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
                    result = {"q": q_out}
                    ik_st = getattr(session, "_last_ik_status", None)
                    if isinstance(ik_st, dict):
                        result["ik_status"] = dict(ik_st)
                elif op == "compute_fk":
                    assert session is not None
                    pos, quat = session.compute_fk(req["q"])
                    result = {"pos": pos, "quat_wxyz": quat}
                elif op == "close":
                    if session is not None:
                        session.close()
                        session = None
                    result = None
                else:
                    raise ValueError(f"Unknown RPC op: {op!r}")
                send_msg(_PROTO_OUT, {"ok": True, "result": result})
                if op == "close":
                    break
            except Exception as exc:
                send_msg(
                    _PROTO_OUT,
                    {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                )
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    main()
