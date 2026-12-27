"""Robosuite + MuJoCo Panda contact-rich Wipe environment with paired A/B/C obstacles.

Reuses official robosuite 1.5.2 ``Wipe`` (Panda 7-DoF + WipingGripper + WipeArena
+ force/torque sensors + calibrated RGB-D cameras) inside an isolated
``_robosuite_worker.py`` subprocess via ``SubprocessMujocoControlEnv``, keeping the
parent RL / MCP runtime free of ``mujoco``, ``robosuite``, ``libOSMesa``, and ``libLLVM``.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._subprocess_env import DEFAULT_RPC_TIMEOUT_S
from ._subprocess_env import SubprocessMujocoControlEnv

VARIANTS = ("clear", "case_a", "case_b", "case_c")
WIPE_OBSTACLE_RULE = "Obstacle collisions count only for penetration >0.5 mm. Shallower contact can still exert force."
WIPE_MARKER_RULE = (
    "Wipe at least 16 of 18 markers to pass. "
    "A marker must be within 45 mm of `grip_site` in world XY, with `grip_site` within 35 mm of the table surface in world Z."
)

# Official robosuite Panda actuator limits (N*m) for joints 1..7.
PANDA_TORQUE_LIMITS = np.array([80.0, 80.0, 80.0, 80.0, 80.0, 12.0, 12.0], dtype=np.float64)

# Control loop rate for v1 direct torque stepping: 500 Hz physics / 5 substeps = 100 Hz.
PHYSICS_DT = 0.002
CONTROL_SUBSTEPS = 5
CONTROL_DT = PHYSICS_DT * CONTROL_SUBSTEPS  # 0.01 s (100 Hz)
CONTROL_HZ = 1.0 / CONTROL_DT

# Default public cameras: front + side give unambiguous 3D view of tabletop & overhead obstacles.
DEFAULT_CAMERAS = ("frontview", "sideview")
DEFAULT_IMAGE_WIDTH = 320
DEFAULT_IMAGE_HEIGHT = 240

# Nominal table geometry (shared across variants; case_c adds a hidden per-seed z offset).
BASE_TABLE_OFFSET = np.array([0.15, 0.0, 0.90], dtype=np.float64)
TABLE_FULL_SIZE = (0.50, 0.80, 0.05)


@dataclass(frozen=True)
class ObstacleSpec:
    name: str
    pos: tuple[float, float, float]
    half_size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    kind: str  # "tabletop" or "overhead"


@dataclass(frozen=True)
class SceneConfig:
    variant: str
    seed: int
    table_z: float
    table_height_offset: float
    force_min_n: float
    force_max_n: float
    force_violation_n: float
    force_guard_n: float
    obstacles: tuple[ObstacleSpec, ...]
    region1_centers: tuple[tuple[float, float, float], ...]
    region2_centers: tuple[tuple[float, float, float], ...]
    marker_radius_m: float = 0.022
    max_episode_time_s: float = 120.0

    def public_spec(self) -> dict[str, Any]:
        """Static task contract disclosed to the agent (NO obstacle poses, dirt coords, or hidden offset)."""
        return {
            "variant_family": "panda_wipe_contact_v1",
            "control_hz": CONTROL_HZ,
            "control_dt_s": CONTROL_DT,
            "physics_dt_s": PHYSICS_DT,
            "substeps_per_control_step": CONTROL_SUBSTEPS,
            "wipe_force_window_n": [self.force_min_n, self.force_max_n],
            "force_violation_threshold_n": self.force_violation_n,
            "runner_force_guard_n": self.force_guard_n,
            "nominal_table_z_m": float(BASE_TABLE_OFFSET[2]),
            "max_episode_time_s": self.max_episode_time_s,
            "torque_limits_nm": PANDA_TORQUE_LIMITS.tolist(),
        }

    def full_dict(self) -> dict[str, Any]:
        """Full deterministic scene configuration for verifier & reproducibility logs (NEVER exposed to agent)."""
        return {
            "variant": self.variant,
            "seed": self.seed,
            "table_z": self.table_z,
            "table_height_offset": self.table_height_offset,
            "force_min_n": self.force_min_n,
            "force_max_n": self.force_max_n,
            "force_violation_n": self.force_violation_n,
            "force_guard_n": self.force_guard_n,
            "obstacles": [asdict(obs) for obs in self.obstacles],
            "region1_centers": [list(p) for p in self.region1_centers],
            "region2_centers": [list(p) for p in self.region2_centers],
            "marker_radius_m": self.marker_radius_m,
            "max_episode_time_s": self.max_episode_time_s,
        }


def build_scene_config(variant: str, seed: int = 0) -> SceneConfig:
    """Deterministically build paired A/B/C/clear scene geometry from (variant, seed)."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")

    rng = np.random.default_rng(int(seed) * 10007 + 42)
    dx_jitter = float(rng.uniform(-0.015, 0.015))
    dy_jitter = float(rng.uniform(-0.012, 0.012))

    if variant == "case_c":
        table_offset = float(rng.uniform(-0.012, 0.012))
        force_min, force_max, force_viol, force_guard = 3.0, 28.0, 35.0, 50.0
    else:
        table_offset = float(rng.uniform(-0.006, 0.006))
        force_min, force_max, force_viol, force_guard = 2.0, 35.0, 42.0, 55.0

    table_z = float(BASE_TABLE_OFFSET[2] + table_offset)

    x_base = 0.14 + dx_jitter
    r1_pts = []
    r2_pts = []
    for dx in (-0.032, 0.0, 0.032):
        for dy in (-0.028, 0.0, 0.028):
            r1_pts.append((round(x_base + dx, 4), round(-0.175 + dy_jitter + dy, 4), round(table_z, 4)))
            r2_pts.append((round(x_base + dx, 4), round(+0.175 + dy_jitter + dy, 4), round(table_z, 4)))

    obstacles: list[ObstacleSpec] = []
    if variant in ("case_a", "case_c"):
        obs_z = table_z + 0.032
        obstacles.append(
            ObstacleSpec(
                name="tabletop_obstacle",
                pos=(round(x_base + 0.03, 4), round(dy_jitter, 4), round(obs_z, 4)),
                half_size=(0.075, 0.020, 0.032),
                rgba=(0.88, 0.20, 0.12, 1.0),
                kind="tabletop",
            )
        )

    if variant in ("case_b", "case_c"):
        beam_z = 1.38 + float(rng.uniform(-0.006, 0.006))
        obstacles.append(
            ObstacleSpec(
                name="overhead_obstacle",
                pos=(round(-0.14 + 0.5 * dx_jitter, 4), round(dy_jitter, 4), round(beam_z, 4)),
                half_size=(0.060, 0.080, 0.032),
                rgba=(0.95, 0.72, 0.08, 1.0),
                kind="overhead",
            )
        )

    return SceneConfig(
        variant=variant,
        seed=int(seed),
        table_z=table_z,
        table_height_offset=table_offset,
        force_min_n=force_min,
        force_max_n=force_max,
        force_violation_n=force_viol,
        force_guard_n=force_guard,
        obstacles=tuple(obstacles),
        region1_centers=tuple(r1_pts),
        region2_centers=tuple(r2_pts),
    )


def resolve_robosuite_python() -> Path:
    """Resolve Python interpreter for ``_robosuite_worker.py`` (``ETA_ROBOSUITE_PYTHON`` -> ``ETA_CONTROL_PYTHON`` -> ``sys.executable``)."""
    for env_var in ("ETA_ROBOSUITE_PYTHON", "ETA_CONTROL_PYTHON"):
        raw = os.environ.get(env_var)
        if raw:
            p = Path(raw)
            if not p.is_file():
                raise FileNotFoundError(f"{env_var}={raw!r} does not exist for robosuite worker.")
            return p
    return Path(sys.executable)


class ObstacleWipeEnv(SubprocessMujocoControlEnv):
    """Subprocess-isolated direct-torque MuJoCo simulation over robosuite's Panda Wipe scene."""

    has_gripper: bool = False
    has_ft_sensor: bool = True
    benchmark_label: str = "obstacle_wipe"
    robot_xml_filename: str = "panda_wiper.xml"
    robot_name: str = "Panda (7-DoF + WipingGripper)"
    embodiment: str = "franka_panda"

    def __init__(
        self,
        variant: str = "clear",
        seed: int = 0,
        *,
        camera_names: tuple[str, ...] = DEFAULT_CAMERAS,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        image_height: int = DEFAULT_IMAGE_HEIGHT,
        render_offscreen: bool = True,
        worker_script: Path | None = None,
        rpc_timeout_s: float | None = None,
    ) -> None:
        scene_cfg = build_scene_config(variant, seed)
        py_path = resolve_robosuite_python()
        script = worker_script or Path(__file__).resolve().with_name("_robosuite_worker.py")
        super().__init__(
            py_path=py_path,
            worker_cmd=[str(script)],
            init_payload={
                "op": "init",
                "mode": "wipe",
                "scene_config": scene_cfg.full_dict(),
                "camera_names": tuple(camera_names),
                "image_width": int(image_width),
                "image_height": int(image_height),
                "render_offscreen": bool(render_offscreen),
            },
            variant=scene_cfg.variant,
            task_name=f"wipe_{scene_cfg.variant}",
            seed=int(seed),
            task_family="panda_wipe_contact",
            max_episode_time_s=scene_cfg.max_episode_time_s,
            render_offscreen=render_offscreen,
            image_width=image_width,
            image_height=image_height,
            rpc_timeout_s=DEFAULT_RPC_TIMEOUT_S if rpc_timeout_s is None else rpc_timeout_s,
            preserve_pythonpath=True,
            scene_override=scene_cfg,
        )
        self.marker_positions = np.array(
            list(self.scene.region1_centers) + list(self.scene.region2_centers), dtype=np.float64
        )
        self.marker_region = np.array(
            [1] * len(self.scene.region1_centers) + [2] * len(self.scene.region2_centers), dtype=np.int32
        )

    def reset(self) -> dict[str, Any]:
        res = self._rpc({"op": "reset"})
        self._update_from_snap(res["snap"])
        return self.read_state()

    def export_robot_workspace(self, workspace_dir: Path) -> dict[str, str]:
        """Export robot-only Panda+Wiper MJCF and static calibration to ``workspace_dir/robot/``."""
        from ._mujoco_support import export_mujoco_panda_workspace

        return export_mujoco_panda_workspace(
            self,
            workspace_dir,
            mjcf_filename="panda_wiper.xml",
            robot=self.robot_name,
            ee_site=self._ee_site_name,
            ft_site=self._ft_site_name,
            has_ft_sensor=True,
            curobo_tool_frame=None,
            include_benchmark_fields=True,
            extra_spec={
                "wiper_pad_geometry": {
                    "grip_site_to_pad_bottom_z_m": 0.0,
                    "collision_overhang_past_grip_site_z_m": 0.001,
                    "pad_footprint_xy_m": [0.12, 0.06],
                    "pad_footprint_frame": "tool_frame (0.12 m tool x by 0.06 m tool y)",
                    "world_footprint_xy_by_quat_m": {
                        "default_[0,1,0,0]": [0.12, 0.06],
                        "home_yaw90_[0,0.70711,0.70711,0]": [0.06, 0.12],
                    },
                    "pad_thickness_m": 0.03,
                    "collision_bounds_xyz_m": [0.122, 0.06, 0.031],
                    "effective_wipe_radius_m": 0.045,
                    "effective_wipe_z_tol_m": 0.035,
                    "default_downward_quat_wxyz": [0.0, 1.0, 0.0, 0.0],
                    "home_yaw90_downward_quat_wxyz": [0.0, 0.70711, 0.70711, 0.0],
                    "wiper_downward_rzz_max": -0.80,
                    "panda_hand_to_wiper_tip_m": [0.0, 0.0, 0.03],
                },
                "arm_link_bodies": [
                    "robot0_link1",
                    "robot0_link2",
                    "robot0_link3",
                    "robot0_link4",
                    "robot0_link5",
                    "robot0_link6",
                    "robot0_link7",
                    "robot0_right_hand",
                    "gripper0_right_eef",
                ],
            },
        )
