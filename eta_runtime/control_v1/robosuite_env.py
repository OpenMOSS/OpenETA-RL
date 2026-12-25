"""Generalized official robosuite 1.5.2 Panda manipulation adapter for control_v1.

Wraps any standard single-arm Panda + PandaGripper robosuite task (``Lift``, ``Stack``,
``Door``, ``NutAssemblySquare``, ``NutAssemblyRound``, ``ToolHang``, ``PickPlaceCan``,
``PickPlaceBread``, ``PickPlaceCereal``, ``PickPlaceMilk``, ``PickPlaceSingle``) behind
the exact same 100 Hz direct-torque + calibrated RGB-D + robot-only workspace interface
used by ``ObstacleWipeEnv``, running physics & rendering inside an isolated
``_robosuite_worker.py`` subprocess via ``SubprocessMujocoControlEnv``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._subprocess_env import DEFAULT_RPC_TIMEOUT_S
from ._subprocess_env import SubprocessMujocoControlEnv, _contact_force_safety_note
from .wipe_env import (
    CONTROL_DT,
    CONTROL_HZ,
    CONTROL_SUBSTEPS,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    PANDA_TORQUE_LIMITS,
    PHYSICS_DT,
    resolve_robosuite_python,
)

ROBOSUITE_TASK_ALIASES: dict[str, str] = {
    "lift": "Lift",
    "stack": "Stack",
    "door": "Door",
    "nut_square": "NutAssemblySquare",
    "nut_round": "NutAssemblyRound",
    "tool_hang": "ToolHang",
    "pick_place_can": "PickPlaceCan",
    "pick_place_bread": "PickPlaceBread",
    "pick_place_cereal": "PickPlaceCereal",
    "pick_place_milk": "PickPlaceMilk",
    "pick_place_single": "PickPlaceSingle",
}

SUPPORTED_ROBOSUITE_TASKS: tuple[str, ...] = tuple(ROBOSUITE_TASK_ALIASES.values())

_PICKPLACE_VIEW_FRAME = (
    "as viewed in agentview/frontview "
    "(front/back = nearer/farther from camera, lower/upper in image, left/right = image-left/image-right), "
    "with the object body origin at 0.80 < world_z < 0.90 m"
)

ROBOSUITE_TASK_DESCRIPTIONS: dict[str, str] = {
    "Lift": (
        "Grasp the red wooden cube on the table with the Panda parallel-jaw gripper and lift its "
        "body center strictly more than 4 cm above the table surface, keeping the cube grasped and held aloft "
        "for at least 0.10 s (10 consecutive control steps) when submitting."
    ),
    "Stack": (
        "Pick up the smaller red wooden cube with the Panda parallel-jaw gripper and place it "
        "on top of the larger green wooden cube (so the red cube rests in physical contact atop "
        "the green cube, strictly > 4 cm above the table), then open the gripper to release the "
        "red cube without knocking the stack over."
    ),
    "Door": (
        "Grasp or hook the metal door lever handle and rotate it against its return spring "
        "until the latch clears the strike plate, then pull the door open along its hinge arc until "
        "the door swings strictly past 0.3 rad. At submission, the door must still be open strictly "
        "past 0.3 rad (releasing the handle is optional)."
    ),
    "NutAssemblySquare": (
        "Grasp the brass-colored square nut by its protruding handle, lift it clear above the "
        "pegs, align its square hole (in XY and yaw orientation) over the matching brass-colored square "
        "peg (not the silver round peg), and lower it onto the peg (nut body origin within "
        "abs(dx) < 3 cm, abs(dy) < 3 cm of the peg and < 5 cm above the tabletop), then open the "
        "gripper to release the nut and retract the EEF site > 4.24 cm from the nut body origin."
    ),
    "NutAssemblyRound": (
        "Grasp the silver-colored round (octagonal-ring) nut by its protruding handle, lift it clear above the pegs, "
        "align its central hole over the matching silver-colored cylindrical peg (not the brass square peg), "
        "and lower it onto the peg (nut body origin within abs(dx) < 3 cm, abs(dy) < 3 cm of the peg "
        "and < 5 cm above the tabletop), then open the gripper to release the nut and retract the EEF site "
        "> 4.24 cm from the nut body origin."
    ),
    "ToolHang": (
        "Insert the L-shaped frame's tapered tip into the green-rimmed slot and release it with the tip "
        "< 5 cm from the stand base center and the stand < 10 deg from vertical. Hang the wrench's LARGER "
        "ring end in contact with the horizontal bar, with its center < 6.75 mm from the hook axis and strictly past "
        "5% of the tip-to-elbow span from the tip, then release and retract until gripper contact is zero."
    ),
    "PickPlaceCan": (
        "Grasp the red soda can in the left light-wood bin and place its body origin inside the matching "
        "front-right quadrant (marked by the translucent gray soda-can silhouette) of the 4-compartment "
        f"dark-wood bin on the right, {_PICKPLACE_VIEW_FRAME}, then open the gripper to release it and "
        "retract the EEF site > 4.24 cm from the can body origin."
    ),
    "PickPlaceBread": (
        "Grasp the tan bread loaf in the left light-wood bin and place its body origin inside the matching "
        "front-left quadrant (marked by the translucent gray bread-loaf silhouette) of the 4-compartment "
        f"dark-wood bin on the right, {_PICKPLACE_VIEW_FRAME}, then open the gripper to release it and "
        "retract the EEF site > 4.24 cm from the bread body origin."
    ),
    "PickPlaceCereal": (
        "Grasp the rectangular cereal box in the left light-wood bin and place its body origin inside the "
        "matching back-right quadrant (marked by the translucent gray cereal-box silhouette) of the "
        f"4-compartment dark-wood bin on the right, {_PICKPLACE_VIEW_FRAME}, then open the gripper to "
        "release it and retract the EEF site > 4.24 cm from the cereal box body origin."
    ),
    "PickPlaceMilk": (
        "Grasp the milk carton in the left light-wood bin and place its body origin inside the matching "
        "back-left quadrant (marked by the translucent gray milk-carton silhouette) of the 4-compartment "
        f"dark-wood bin on the right, {_PICKPLACE_VIEW_FRAME}, then open the gripper to release it and "
        "retract the EEF site > 4.24 cm from the milk carton body origin."
    ),
    "PickPlaceSingle": (
        "Identify the single spawned object in the left light-wood bin (either a milk carton, bread loaf, "
        "cereal box, or red soda can), grasp it, and place its body origin inside its matching quadrant of "
        "the 4-compartment dark-wood bin on the right—identified by the matching translucent gray silhouette "
        "(milk carton: back-left, bread loaf: front-left, cereal box: back-right, soda can: front-right), "
        f"{_PICKPLACE_VIEW_FRAME}—then open the gripper to release it and retract the EEF site > 4.24 cm "
        "from the object body origin."
    ),
}

ROBOSUITE_RAW_TASK_DESCRIPTIONS: dict[str, str] = {
    "Lift": "Lift the red cube off the table.",
    "Stack": "Stack the red cube on top of the green cube.",
    "Door": "Open the door.",
    "NutAssemblySquare": "Place the square nut onto the square peg.",
    "NutAssemblyRound": "Place the round nut onto the round peg.",
    "ToolHang": "Insert the frame into the stand and hang the wrench on the frame.",
    "PickPlaceCan": "Pick up the soda can and place it into its matching bin.",
    "PickPlaceBread": "Pick up the bread loaf and place it into its matching bin.",
    "PickPlaceCereal": "Pick up the cereal box and place it into its matching bin.",
    "PickPlaceMilk": "Pick up the milk carton and place it into its matching bin.",
    "PickPlaceSingle": "Pick up the object and place it into its matching bin.",
}

# Exact hand->grip_site fixed transform verified against MuJoCo robosuite 1.5.2 PandaGripper.
PANDA_HAND_TO_GRIP_SITE_TRANSFORM = [0.0, 0.0, 0.097, 0.707107, 0.0, 0.0, -0.707107]
GRIPPER_MIN_WIDTH_M = 0.0
GRIPPER_MAX_WIDTH_M = 0.08


def resolve_robosuite_task_name(variant: str) -> str | None:
    """Resolve ``robosuite:<Task>`` or short alias to a canonical robosuite 1.5.2 task name."""
    raw = variant.strip()
    if raw.startswith("robosuite:"):
        task = raw.split(":", 1)[1].strip()
        if task in SUPPORTED_ROBOSUITE_TASKS:
            return task
        alias = ROBOSUITE_TASK_ALIASES.get(task.lower())
        if alias is not None:
            return alias
        raise ValueError(
            f"Unsupported robosuite task {task!r}; supported: {SUPPORTED_ROBOSUITE_TASKS}"
        )
    if raw in SUPPORTED_ROBOSUITE_TASKS:
        return raw
    return ROBOSUITE_TASK_ALIASES.get(raw.lower())


@dataclass(frozen=True)
class ManipulationSceneConfig:
    """Static + verifier metadata for a generalized robosuite manipulation episode."""

    variant: str
    task_name: str
    seed: int
    force_violation_n: float = 115.0
    force_guard_n: float = 125.0
    max_episode_time_s: float = 180.0
    task_family: str = "robosuite_manipulation"

    def public_spec(self) -> dict[str, Any]:
        return {
            "variant_family": "panda_robosuite_manipulation_v1",
            "task_name": self.task_name,
            "control_hz": CONTROL_HZ,
            "control_dt_s": CONTROL_DT,
            "physics_dt_s": PHYSICS_DT,
            "substeps_per_control_step": CONTROL_SUBSTEPS,
            "force_violation_threshold_n": self.force_violation_n,
            "runner_force_guard_n": self.force_guard_n,
            "max_episode_time_s": self.max_episode_time_s,
            "torque_limits_nm": PANDA_TORQUE_LIMITS.tolist(),
            "has_gripper": True,
            "gripper_width_range_m": [GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M],
        }

    def full_dict(self) -> dict[str, Any]:
        return {
            "task_family": self.task_family,
            "variant": self.variant,
            "task_name": self.task_name,
            "seed": self.seed,
            "force_violation_n": self.force_violation_n,
            "force_guard_n": self.force_guard_n,
            "max_episode_time_s": self.max_episode_time_s,
        }


class RobosuitePandaEnv(SubprocessMujocoControlEnv):
    """Subprocess-isolated 100 Hz torque + gripper wrapper over official robosuite 1.5.2 Panda tasks."""

    has_gripper: bool = True
    has_ft_sensor: bool = True
    benchmark_label: str = "robosuite"
    robot_xml_filename: str = "panda_gripper.xml"
    robot_name: str = "Panda (7-DoF + PandaGripper)"
    embodiment: str = "franka_panda"

    def __init__(
        self,
        *,
        task_name: str,
        variant: str | None = None,
        seed: int = 0,
        render_offscreen: bool = True,
        camera_names: tuple[str, ...] | None = None,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        image_height: int = DEFAULT_IMAGE_HEIGHT,
        worker_script: Path | None = None,
        rpc_timeout_s: float | None = None,
    ) -> None:
        if task_name not in SUPPORTED_ROBOSUITE_TASKS:
            raise ValueError(
                f"Unsupported robosuite task {task_name!r}; supported: {SUPPORTED_ROBOSUITE_TASKS}"
            )
        eff_variant = variant or f"robosuite:{task_name}"
        scene_cfg = ManipulationSceneConfig(
            variant=eff_variant,
            task_name=task_name,
            seed=int(seed),
            max_episode_time_s=240.0 if task_name == "ToolHang" else ManipulationSceneConfig.max_episode_time_s,
        )
        py_path = resolve_robosuite_python()
        script = worker_script or Path(__file__).resolve().with_name("_robosuite_worker.py")
        super().__init__(
            py_path=py_path,
            worker_cmd=[str(script)],
            init_payload={
                "op": "init",
                "mode": "robosuite",
                "task_name": task_name,
                "seed": int(seed),
                "render_offscreen": bool(render_offscreen),
                "camera_names": tuple(camera_names) if camera_names is not None else None,
                "image_width": int(image_width),
                "image_height": int(image_height),
            },
            variant=eff_variant,
            task_name=task_name,
            seed=int(seed),
            task_family="robosuite_manipulation",
            max_episode_time_s=scene_cfg.max_episode_time_s,
            render_offscreen=render_offscreen,
            image_width=image_width,
            image_height=image_height,
            rpc_timeout_s=DEFAULT_RPC_TIMEOUT_S if rpc_timeout_s is None else rpc_timeout_s,
            preserve_pythonpath=True,
            scene_override=scene_cfg,
        )

    def task_description(self) -> str:
        base_desc = ROBOSUITE_TASK_DESCRIPTIONS.get(
            self.task_name, f"Complete the robosuite {self.task_name} manipulation task cleanly."
        )
        return (
            f"[{self.task_name}] {base_desc} "
            f"Keep upper-arm links collision-free from the table. "
            f"{_contact_force_safety_note(self.scene.force_violation_n, self.scene.force_guard_n)}"
        )

    def raw_task_description(self) -> str:
        """Return a minimal stock task prompt plus generic safety boilerplate (no per-task verifier thresholds)."""
        base_desc = ROBOSUITE_RAW_TASK_DESCRIPTIONS.get(
            self.task_name, f"Complete the {self.task_name} manipulation task."
        )
        return (
            f"[{self.task_name}] {base_desc} "
            f"Keep upper-arm links collision-free from the table. "
            f"{_contact_force_safety_note(self.scene.force_violation_n, self.scene.force_guard_n)}"
        )

    def export_robot_workspace(self, workspace_dir: Path) -> dict[str, str]:
        """Export standalone Panda + PandaGripper MJCF and static spec."""
        from ._mujoco_support import export_mujoco_panda_workspace
        from .controllers import panda_gripper_spec

        return export_mujoco_panda_workspace(
            self,
            workspace_dir,
            mjcf_filename=self.robot_xml_filename,
            robot=self.robot_name,
            ee_site=self._ee_site_name,
            ft_site=self._ft_site_name,
            has_ft_sensor=True,
            include_benchmark_fields=True,
            extra_spec=panda_gripper_spec(
                self.ee_pose()[2] if getattr(self, "_snap", None) else None,
                PANDA_HAND_TO_GRIP_SITE_TRANSFORM,
                base_to_world=self._base_to_world,
            ),
        )
