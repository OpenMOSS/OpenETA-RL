"""Stage 2 RoboTwin-CPU (lavapipe SAPIEN bimanual) adapter for control_v1.

Bridges RoboTwin ``aloha-agilex`` dual-arm (2 x 6-DoF ARX5 arms + parallel-jaw
grippers) tasks running on CPU PhysX + Mesa lavapipe Vulkan rasterization via an
isolated subprocess (``_robotwin_worker.py``).

Design invariants:
* **Process & library isolation**: runs inside ``robotwin-cpu/runtime/.venv/bin/python``
  (Python 3.10 + SAPIEN 3.0.1 + CPU Torch + Mesa lavapipe), stripping parent
  ``PYTHONPATH`` and ``is_portability_driver`` from the lavapipe Vulkan ICD.
* **Honest dual-arm contract**: ``robot_spec.json`` declares both ``left`` and
  ``right`` 6-DoF arms, ``control_modes_supported`` (joint PD + Pinocchio IK/pose;
  no fake direct-torque MuJoCo MJCF), TCP geometry, and calibrated cameras.
* **Calibrated RGB-D + zero workspace ``.npy`` leaks**: ``unproject_pixel()`` uses
  exact SAPIEN OpenCV intrinsics and ``cam2world`` extrinsics; ``export_robot_workspace()``
  writes the robot-only URDF, referenced meshes, and ``robot_spec.json`` (ZERO scene actors/poses, ZERO ``.npy``).
* **Audited task instructions**: ``ROBOTWIN_AUDITED_CLARIFICATIONS`` fixes template
  placeholders (``{a}``), angle-bracket markup, typos, ambiguous world-axis directions,
  missing gripper open/close conditions, and strict ``check_success()`` margins
  across all 50 RoboTwin tasks without leaking scene coordinates.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ._robotwin_control import (
    GRIPPER_SLEW_STEP,
    MAX_ARM_JOINT_SLEW_RAD_S,
    MAX_ARM_JOINT_VEL_RAD_S,
)
from ._subprocess_env import DEFAULT_RPC_TIMEOUT_S, _StderrDrain, _rpc_subprocess, _validate_render_resolution
from ._subprocess_env import (
    _check_worker_alive,
    _latch_rpc_failure,
    unproject_calibrated_pixel,
)

from .wipe_env import DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH

# Optional default paths; override via ETA_ROBOTWIN_PYTHON / ETA_ROBOTWIN_ROOT / ETA_ROBOTWIN_VULKAN_ICD.
DEFAULT_ROBOTWIN_PYTHON_CANDIDATES: tuple[Path, ...] = (
)
DEFAULT_ROBOTWIN_ROOT_CANDIDATES: tuple[Path, ...] = (
)
DEFAULT_ROBOTWIN_VULKAN_ICD_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"),
)
DEFAULT_ROBOTWIN_LIB_DIRS: tuple[Path, ...] = (
)

ALOHA_GRIPPER_MIN_WIDTH_M = 0.0
ALOHA_GRIPPER_MAX_WIDTH_M = 0.09
ALOHA_ARM_DOF = 6
ALOHA_TOTAL_ARM_DOF = 12
ALOHA_VALID_ARMS = ("left", "right", "dual")

# Curated subset spanning single-arm precision, articulated mechanisms,
# orientation-constrained placement, and bimanual coordination.
ROBOTWIN_CURATED_TASKS: tuple[str, ...] = (
    "adjust_bottle",
    "click_bell",
    "click_alarmclock",
    "press_stapler",
    "turn_switch",
    "open_laptop",
    "open_microwave",
    "place_empty_cup",
    "place_fan",
    "place_shoe",
    "place_mouse_pad",
    "place_a2b_left",
    "place_a2b_right",
    "move_playingcard_away",
    "rotate_qrcode",
    "place_phone_stand",
    "place_object_scale",
    "stack_blocks_two",
    "stack_blocks_three",
    "blocks_ranking_rgb",
    "lift_pot",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "place_dual_shoes",
    "place_burger_fries",
    "place_cans_plasticbox",
    "place_can_basket",
    "put_object_cabinet",
    "scan_object",
)

# Audited clarifications derived strictly from third_party/robotwin-cpu/envs/*.py check_success().
# Zero ground-truth object coordinates or hidden table offsets leaked.
ROBOTWIN_AUDITED_CLARIFICATIONS: dict[str, str] = {
    "adjust_bottle": (
        "Pick up the horizontally lying bottle using the arm on the side of the bottle's initial "
        "bottom base (left arm when the bottle's bottom faces left/-X and its cap/neck points "
        "right/+X; right arm when its bottom faces right/+X and its cap/neck points left/-X), "
        "and hold it upright at submit so its functional reference point (near the bottle's axial "
        "midpoint, roughly halfway between base and cap) is past |x| > 0.15 m on that same "
        "arm's side (x < -0.15 m for left arm, x > +0.15 m for right arm) and above z > 0.90 m."
    ),
    "beat_block_hammer": (
        "Use the arm on the block's side to grasp the hammer handle, align the hammer head "
        "within < 2 cm per XY axis of the block's top target point, and bring the hammer head "
        "into physical contact with the block."
    ),
    "blocks_ranking_rgb": (
        "Arrange the red, green, and blue blocks in a single row from left (-X) to right (+X) in "
        "strict order red -> green -> blue (adjacent blocks aligned within < 3 cm in Y and < 13 cm "
        "in X), then open BOTH grippers."
    ),
    "blocks_ranking_size": (
        "Arrange all three blocks on the table in a single row from left (-X) to right (+X) in "
        "strict order largest -> medium -> smallest (adjacent blocks aligned within < 3 cm in Y and "
        "< 13 cm in X), then open BOTH grippers."
    ),
    "click_alarmclock": (
        "Use the arm on the alarm clock's side with its gripper closed to press the center of the "
        "top side button on the alarm clock (within < 3 cm per XYZ axis of the button contact point)."
    ),
    "click_bell": (
        "Use the arm on the bell's side with its gripper closed to press the top-center button of "
        "the bell (within < 2.5 cm per XY axis and < 3 cm in Z of the top center)."
    ),
    "dump_bin_bigbin": (
        "Grasp the small tabletop trash bin, move it over the large floor dustbin on the left (-X side), "
        "and tilt/pour until all 5 garbage balls land inside the large floor bin (ball z in 0.13-0.25 m, "
        "not dropped on the room floor), keeping the small bin's origin at z >= 1.00 m at submit."
    ),
    "grab_roller": (
        "Use BOTH arms simultaneously to grasp opposite ends of the roller on the table, keep BOTH "
        "grippers closed, and lift the roller body above 0.80 m."
    ),
    "handover_block": (
        "Use the left arm to grasp the red block on the table, transfer/hand it over to the right "
        "arm, place the long block standing upright with its bottom end centered on the blue target "
        "pad (within < 3 cm per XY axis and < 1 cm Z), then open the right gripper."
    ),
    "handover_mic": (
        "Use the arm on the microphone's side to grasp the microphone, hand it over to the opposite "
        "arm so ONLY the receiving arm closes on the microphone and the initial arm opens. Hold "
        "the microphone's functional point 0 above 0.92 m and on the receiving arm's side "
        "(world X < 0 for left, X > 0 for right)."
    ),
    "hanging_mug": (
        "Use the left arm to pick up the mug, transfer it to the right arm, and hook its handle "
        "onto the rack hook (within < 2 cm XY of the hook midpoint and > 0.86 m height), then open "
        "the right gripper."
    ),
    "lift_pot": (
        "Use BOTH arms simultaneously to grasp the left and right side handles of the kitchen "
        "pot (keeping each gripper TCP within < 6 cm 3D of its handle contact point, "
        "which sits at the outer edge of each side handle ~11.3-12.1 cm from the pot center) "
        "and lift the pot clear of the table to body-origin z > 0.82 m with tilt < 36.87 deg "
        "from vertical (dot product > 0.8)."
    ),
    "move_can_pot": (
        "Use the arm on the can's side to pick up the can and set it upright on the table beside the "
        "pot on that same arm's outer side (< 20 cm in X and < 3.5 cm in Y from the pot). "
        "Roll and pitch must each be less than 15 degrees from upright (90 degrees roll and "
        "0 degrees pitch), and the can's origin must be no higher than the pot's initial origin "
        "height plus 1 mm. Open both grippers."
    ),
    "move_pillbottle_pad": (
        "Use the arm on the pillbottle's side to pick up the pillbottle and seat it upright on the "
        "target pad (within < 3 cm per XY axis and < 5 mm of seated height), then open BOTH grippers."
    ),
    "move_playingcard_away": (
        "Use the arm on the playing card's side to pick up or slide the card along world -X or +X "
        "(|x| > 0.23 m; NOT along +/-Y), then open BOTH grippers."
    ),
    "move_stapler_pad": (
        "Use the arm on the stapler's side to pick it up and place it flat on the colored target mat "
        "(< 2 cm per XY axis, < 1 cm Z), long axis within 2.29 deg of either world X direction. Open both grippers."
    ),
    "open_laptop": (
        "Use the left arm whenever the laptop's front opening edge is angled at all toward the "
        "left (-X) side, or the right arm when angled toward the right (+X) side (or "
        "dead-straight -Y), and open the lid at least 40% (>= 40%) of its hinge range while "
        "keeping that arm's gripper TCP strictly within < 10 cm 3D of the laptop asset's scored "
        "contact reference point (whose position varies by laptop model across the lid/base)."
    ),
    "open_microwave": (
        "Pull the microwave door open along its hinge arc at least 60% (>= 60%) of the door's "
        "opening range. Note: this microwave hinge opens well past 90 deg (full travel ~145-165 deg), "
        "so 60% requires opening to at least ~95-100 deg (pull near the mechanical open stop — do NOT "
        "stop at 50-85 deg) and keeping the door open at submit."
    ),
    "pick_diverse_bottles": (
        "Use the left arm to pick up the left bottle and the right arm to pick up the right bottle, "
        "holding BOTH bottles aloft simultaneously at submit so each bottle's functional reference point "
        "(near its axial midpoint, roughly halfway between base and cap) is above "
        "z > 0.89 m inside the front-center holding zones on the robot's side of the table "
        "(y in (-0.205, -0.005) m — NOT y > 0; left in x in (-0.16, +0.04) m, "
        "right in x in (-0.04, +0.16) m)."
    ),
    "pick_dual_bottles": (
        "Use the left arm to pick up the left bottle and the right arm to pick up the right bottle, "
        "holding BOTH bottles aloft simultaneously at submit so each bottle's functional reference point "
        "(near its axial midpoint, roughly halfway between base and cap) is above "
        "z > 0.89 m inside the front-center holding zones on the robot's side of the table "
        "(y in (-0.205, -0.005) m — NOT y > 0; left in x in (-0.16, +0.04) m, "
        "right in x in (-0.04, +0.16) m)."
    ),
    "place_a2b_left": (
        "On the table, place object A to the world -X side (left) of object B, with radial XY origin-to-origin "
        "distance 8 cm < d < 20 cm and < 5 cm separation in Y. Open both grippers."
    ),
    "place_a2b_right": (
        "On the table, place object A to the world +X side (right) of object B. The radial XY "
        "distance d between their origins must satisfy 8 cm < d < 20 cm, with < 5 cm separation "
        "in Y. Open both grippers."
    ),
    "place_bread_basket": (
        "Place every spawned bread piece in the breadbasket. Each bread origin must be less than "
        "5 cm from the basket origin along each XY axis, with z above 0.73 m plus the "
        "table-height offset. Open both grippers."
    ),
    "place_bread_skillet": (
        "Finish with the bread in the lifted pan (pan clear of the table), within < 3.5 cm per XY axis of the pan center "
        "and with bread origin Z within [-2, +8] cm relative to the pan center, with the pan-center reference and bread "
        "origin both more than 2 cm above the tabletop and at least one gripper open."
    ),
    "place_burger_fries": (
        "Pick up the hamburger and the french fries and place the hamburger into the left "
        "compartment of the tray and the french fries into the right compartment of the tray "
        "(each food item's functional reference point within < 8 cm radial XY of its compartment's functional reference point), then open BOTH grippers."
    ),
    "place_can_basket": (
        "Keep the can centered in and touching the lifted basket (|dx|+|dy|+|dz| < 15 cm), clear "
        "of the table. Each object's pose origin must finish > 2 cm above its own initial height, with the basket upright (< 60 deg tilt from vertical)."
    ),
    "place_cans_plasticbox": (
        "Pick up both cans and place them inside the open rectangular plastic box (each can's pose origin within "
        "< 4 cm radial XY of the nearer of the two box target positions along the box's Y centerline — one in the "
        "front/-Y half ~2-3 cm from box center and one in the rear/+Y half ~3-4 cm from box center; note: each can's "
        "scored pose origin is at its bottom end-cap, ~4.7 cm from the cylinder midpoint, so align each can's "
        "bottom end-cap rather than its visual midpoint to the target), then open BOTH grippers."
    ),
    "place_container_plate": (
        "Pick up the container and place it centered on the plate using either or both arms "
        "(within < 5 cm per XY axis and < 3 cm Z), then open BOTH grippers."
    ),
    "place_dual_shoes": (
        "Pick up both shoes and place them side by side inside the shoebox with BOTH shoe tips "
        "pointing to the world left (-X): place the shoe starting on the left (-X) side into the "
        "FRONT (-Y, -4 cm Y from shoebox center) lane and the shoe starting on the right (+X) side into the "
        "REAR (+Y, +4 cm Y from shoebox center) lane (each within < 5 cm per XY axis of its target), then open BOTH grippers. "
        "Seat each shoe with its origin Z within < 3 cm of the shoebox origin Z + 1 cm. "
        "Keep both shoes flat (soles down), aligned to target quaternion (w, x, y, z) = "
        "(0.5, 0.5, -0.5, -0.5) with componentwise error < 0.07 after choosing nonnegative w."
    ),
    "place_empty_cup": (
        "Pick up the empty cup and place it centered on the coaster using either or both arms "
        "(cup bottom functional point within < 3.5 cm XY radius and < 1.5 cm Z of the coaster top functional point), then open BOTH grippers."
    ),
    "place_fan": (
        "Use the arm on the fan's side to grasp the fan, place it upright on the colored mat "
        "(within < 4 cm XYZ) with the fan blades/front facing toward the robot (world -Y), then "
        "open BOTH grippers."
    ),
    "place_mouse_pad": (
        "Use the arm on the mouse's side to place it flat on the colored mouse pad (< 1.5 cm X, < 1.2 cm Y), "
        "with its long axis aligned along world Y (parallel to the mouse pad's long axis, forward or backward within ~25 deg yaw) "
        "and with mouse orientation q ≈ (0.707, 0.707, 0.0, 0.0) (w, x, y, z) or its 180-degree world-Z rotation. Open both grippers."
    ),
    "place_object_basket": (
        "Keep the target object centered in and touching the lifted basket (|dx|+|dy|+|dz| < 15 cm), "
        "clear of the table. Each object's pose origin must finish > 2 cm above its own initial height, with the basket upright (< 60 deg tilt from vertical)."
    ),
    "place_object_scale": (
        "Place the target object on the electronic scale's pan so its pose origin is within < 3.5 cm radial XY "
        "distance from the pan reference point and at z > pan reference height - 1 cm. At submit, the gripper on "
        "the object's starting side must be open."
    ),
    "place_object_stand": (
        "Use the arm on the object's side to pick up the object and place it centered on the "
        "display stand (within < 3 cm per XY axis), then open BOTH grippers."
    ),
    "place_phone_stand": (
        "Use the arm on the phone's side to pick up the phone and place it on the phone stand's elevated front cradle ledge "
        "so the phone's initial front (-Y, robot-facing) short end (functional_point(0)) sits "
        "within < 4.5 cm X and < 4 cm Y/Z of the cradle slot, then open BOTH grippers. "
        "Note: the phone's two short ends look nearly symmetric in RGB, so track which end started facing -Y from the initial pose rather than guessing by appearance."
    ),
    "place_shoe": (
        "Use the arm on the shoe's side to pick up the shoe and place it centered on the blue mat "
        "(< 5 cm X, < 2 cm Y), flat with its tip pointing to the world left (-X). Align the full "
        "orientation to the target quaternion (w, x, y, z) = (0.5, 0.5, -0.5, -0.5) with "
        "componentwise error < 0.07 after choosing the sign with nonnegative w. Open both grippers."
    ),
    "press_stapler": (
        "Use the arm on the stapler's side to press down onto the top pressing pad of the stapler "
        "(within < 3 cm per XYZ axis of the top contact point)."
    ),
    "put_bottles_dustbin": (
        "Drop all three bottles into the dustbin on the left (-X). Each bottle origin must finish at 0.20 m < z < 0.70 m "
        "and be < 22.1 cm in X and < 32.5 cm in Y from the dustbin center."
    ),
    "put_object_cabinet": (
        "The lower cabinet drawer (the lower pull bar) starts closed. Pull it open and place the target object "
        "centered on the lower drawer's interior floor (toward the front-center of the drawer, not the rear). "
        "The verifier checks the object's root pose origin (not its visual edges) against the lower drawer's "
        "interior center reference point (which moves out with the lower drawer and sits ~8.3 cm behind the "
        "front pull bar, forward of the drawer's geometric depth center) with a strict < 5 cm tolerance "
        "per XY axis and 0.7 cm < origin rise < 12 cm from its initial height. "
        "At submit, the gripper on the object's starting side must be open."
    ),
    "rotate_qrcode": (
        "Use the arm on the QR code sign's side to set the sign's stand base flat on the tabletop "
        "(retaining the printed panel's built-in tilt) with the printed QR code face (not the solid-black "
        "rear face) pointing toward the robot (world -Y), aligned to target quaternion (w, x, y, z) = "
        "(0.707, 0.707, 0.0, 0.0) with componentwise error < 0.05 after choosing nonnegative w "
        "(~±8 deg yaw alignment to world -Y; note the sign's initial yaw is randomized), with sign "
        "origin z < tabletop + 1 cm (0.75 m plus the table-height offset), then open BOTH grippers."
    ),
    "scan_object": (
        "Lift the barcode scanner and tea-box with opposite arms and keep both grippers closed. Aim the scan ray "
        "from scanner FP0 along its local +Z toward the tea-box origin, with 0 < projection < 7 cm along the ray "
        "and < 2.5 cm per XYZ residual component."
    ),
    "shake_bottle": (
        "Finish with the bottle origin more than 6 cm above the tabletop."
    ),
    "shake_bottle_horizontally": (
        "Use the arm on the bottle's side to lift and shake it horizontally without dropping it. "
        "Finish with the bottle origin more than 6 cm above the tabletop."
    ),
    "stack_blocks_three": (
        "Stack the red, green, and blue blocks vertically on the table with green centered atop red "
        "and blue centered atop green (within < 2.5 cm per XY axis and < 1.2 cm Z of each 5 cm "
        "step), then open BOTH grippers."
    ),
    "stack_blocks_two": (
        "Stack the green block stably centered atop the red block on the table using either or "
        "both arms (within < 2.5 cm per XY axis and < 1.2 cm Z of the 5 cm stack height), then "
        "open BOTH grippers."
    ),
    "stack_bowls_three": (
        "Stack three bowls nested upright with < 4 cm per XY axis between adjacent bowls sorted bottom-to-top, "
        "then open BOTH grippers. Bottom, middle, and top bowl origins must finish less than 2 cm, 5 cm, and 9 cm above the tabletop, respectively. "
        "Note: each bowl's local origin sits at the base (~5.0 cm below the visual rim, z_origin ≈ z_rim - 0.0498 m) with local +Y pointing upward."
    ),
    "stack_bowls_two": (
        "Stack both bowls nested upright atop one another on the table (centers aligned within "
        "< 4 cm per XY axis), then open BOTH grippers. Bottom and top bowl origins must finish "
        "less than 2 cm and 5 cm above the tabletop, respectively."
    ),
    "stamp_seal": (
        "Use the arm on the stamp seal's side to pick up the stamp and place/press it on the "
        "center of the colored target mat (< 1 cm per XY axis), then open BOTH grippers."
    ),
    "turn_switch": (
        "Pivot the moving rocker or toggle in its fixed housing to the end of its travel away from the "
        "reset position. Switch models vary in travel (down to ~7 deg) and orientation; if the rocker "
        "looks nearly flush, probe one side lightly to see whether it pivots, and press the opposite "
        "end if there is no movement. At submission its hinge angle must be at least the joint's "
        "maximum angle minus 0.05 rad (~3 deg)."
    ),
}


def _sanitize_robotwin_prompt_label(val: str) -> str:
    """Allowlist clean alphabetic/hyphen object labels; reject paths, digits, or coordinates."""
    txt = str(val or "").strip()
    if not txt or re.search(r"[/\\<>(){}\[\]\d:=]", txt):
        return ""
    txt = re.sub(r"[-_]+", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip().lower()
    txt = re.sub(r"^(?:the|a|an)\s+", "", txt).strip()
    if txt and len(txt) <= 40 and re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,5}", txt):
        return txt
    return ""


def _interpolate_robotwin_object_labels(
    text: str,
    object_labels: dict[str, str] | None,
) -> str:
    """Substitute object placeholders without rewriting any inserted label."""
    if not object_labels:
        return text
    labels = {
        slot: _sanitize_robotwin_prompt_label(object_labels.get(slot, ""))
        for slot in ("A", "B")
    }

    def replace(match: re.Match[str]) -> str:
        slot = match[1] or match[2] or "B"
        label = labels[slot.upper()]
        return f"the {label}" if label else match[0]

    return re.sub(r"\{([AB])\}|(?i:\bobject\s+([ab])\b|\bthe\s+container\b)", replace, text)


def build_raw_robotwin_instruction(
    task_name: str,
    raw_description: str = "",
    object_labels: dict[str, str] | None = None,
) -> str:
    """Return the original upstream RoboTwin instruction (only resolving ``{A}``/``{B}``/``{a}`` templates)."""
    cleaned = re.sub(r"[<>]", "", raw_description).strip()
    if object_labels:
        safe_labels = {
            k.upper(): _sanitize_robotwin_prompt_label(str(v))
            for k, v in object_labels.items()
        }

        def _replace_placeholder(match: re.Match[str]) -> str:
            key = match.group(1).upper()
            label = safe_labels.get(key, "")
            return f"the {label}" if label else match.group(0)

        cleaned = re.sub(r"\{([AB])\}", _replace_placeholder, cleaned)
    cleaned = re.sub(r"\{[ab]\}", "the appropriate arm", cleaned)
    return cleaned.rstrip(".") + "." if cleaned else f"Complete the {task_name.replace('_', ' ')} task."


def build_audited_robotwin_instruction(
    task_name: str,
    raw_description: str = "",
    object_labels: dict[str, str] | None = None,
) -> str:
    """Return an audited, ambiguity-free public instruction for a RoboTwin task.

    Removes template placeholders (``{a}``) and angle-bracket markup while disclosing
    oracle-verified gripper release, world-X left/right conventions, bimanual roles,
    and runtime-spawned ``{A}``/``{B}`` object identities when available.
    Zero scene coordinates or hidden offsets are ever leaked.
    """
    clarified = ROBOTWIN_AUDITED_CLARIFICATIONS.get(task_name)
    if clarified is None:
        cleaned = re.sub(r"[<>]", "", raw_description).strip()
        cleaned = _interpolate_robotwin_object_labels(cleaned, object_labels)
        cleaned = re.sub(r"\{[ab]\}", "the appropriate arm", cleaned)
        clarified = cleaned.rstrip(".") + "." if cleaned else f"Complete the RoboTwin {task_name} task cleanly."
    elif task_name == "place_object_scale":
        label = _sanitize_robotwin_prompt_label((object_labels or {}).get("B", ""))
        if label:
            clarified = clarified.replace("the target object", f"the {label}", 1)
    elif task_name in ("place_object_basket", "put_object_cabinet", "place_object_stand"):
        label_a = _sanitize_robotwin_prompt_label((object_labels or {}).get("A", ""))
        if label_a:
            if task_name == "place_object_stand":
                clarified = re.sub(r"\bthe object\b", f"the {label_a}", clarified)
            else:
                clarified = clarified.replace("the target object", f"the {label_a}")
    else:
        clarified = _interpolate_robotwin_object_labels(clarified, object_labels)

    return (
        f"[robotwin:{task_name}] {clarified} "
        "Robot: dual-arm ALOHA-AgileX (left 6-DoF arm on -X, right 6-DoF arm on +X; "
        "TCP local +X is the finger approach axis and +Y is jaw opening up to 0.09 m max span)."
    )


def resolve_robotwin_spec(variant: str) -> tuple[str, str] | None:
    """Parse ``robotwin:[clean|random:]<task_name>`` -> ``(task_name, randomization)``, or ``None``."""
    raw = variant.strip()
    if not raw.startswith("robotwin:"):
        return None
    rest = raw.split(":", 1)[1].strip()
    randomization = "clean"
    if ":" in rest:
        mode, task_name = rest.split(":", 1)
        mode, task_name = mode.strip().lower(), task_name.strip()
        if mode not in ("clean", "random"):
            raise ValueError(
                f"Invalid RoboTwin randomization mode {mode!r} in {variant!r}; expected 'clean' or 'random'"
            )
        randomization = mode
    else:
        task_name = rest
    if not task_name or not re.fullmatch(r"[A-Za-z0-9_]+", task_name):
        raise ValueError(
            f"Invalid RoboTwin variant {variant!r}; expected 'robotwin:<task_name>' or 'robotwin:random:<task_name>'"
        )
    return task_name, randomization


def resolve_robotwin_variant(variant: str) -> str | None:
    """Parse ``robotwin:[clean|random:]<task_name>`` -> ``<task_name>``, or ``None`` if not a RoboTwin variant."""
    spec = resolve_robotwin_spec(variant)
    return None if spec is None else spec[0]


def _prepare_lavapipe_icd(icd_source: Path) -> Path:
    """Strip ``is_portability_driver`` from Mesa lavapipe ICD so SAPIEN Vulkan discovers it."""
    manifest = json.loads(icd_source.read_text(encoding="utf-8"))
    library = manifest.get("ICD", {}).get("library_path", "")
    if "lvp" not in str(library):
        raise ValueError(f"Vulkan ICD {icd_source} does not point to Mesa lavapipe (lvp): {library!r}")
    if not manifest.get("ICD", {}).get("is_portability_driver"):
        return icd_source

    manifest["ICD"].pop("is_portability_driver", None)
    cache_dir = Path(tempfile.gettempdir()) / f"eta-lavapipe-{os.getuid()}"
    cache_dir.mkdir(mode=0o700, exist_ok=True)
    try:
        os.chmod(cache_dir, 0o700)
    except OSError:
        pass
    payload = json.dumps(manifest, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    selected = cache_dir / f"{digest}.json"
    if not selected.is_file():
        # Write via temp file + atomic replace so concurrent workers never read a 0-byte/truncated ICD.
        fd, tmp_name = tempfile.mkstemp(prefix=f".{digest}.", suffix=".tmp", dir=str(cache_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, selected)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    return selected


def _disk_tmp_root() -> str | None:
    """Prefer NVMe ``/jobutils/eta-tmp`` (fallback ``/var/tmp``) over RAM-backed ``/tmp`` tmpfs."""
    jobutils = Path("/jobutils")
    if jobutils.is_dir() and os.access(jobutils, os.W_OK | os.X_OK):
        cand = jobutils / "eta-tmp"
        try:
            cand.mkdir(parents=True, exist_ok=True)
            if os.geteuid() == 0:
                os.chmod(cand, 0o1777)
            return str(cand)
        except OSError:
            pass
    var_tmp = Path("/var/tmp")
    if var_tmp.is_dir() and os.access(var_tmp, os.W_OK | os.X_OK):
        return str(var_tmp)
    return None


def _resolve_robotwin_runtime() -> tuple[Path, Path, Path | None]:
    py_env = os.environ.get("ETA_ROBOTWIN_PYTHON")
    root_env = os.environ.get("ETA_ROBOTWIN_ROOT")
    icd_env = os.environ.get("ETA_ROBOTWIN_VULKAN_ICD")

    py_path: Path | None = Path(py_env) if py_env else None
    if py_path is None:
        for cand in DEFAULT_ROBOTWIN_PYTHON_CANDIDATES:
            if cand.is_file():
                py_path = cand
                break
    if py_path is None or not py_path.is_file():
        raise FileNotFoundError(
            "No RoboTwin-CPU Python interpreter found. Set ETA_ROBOTWIN_PYTHON or install under "
            f"{[str(p) for p in DEFAULT_ROBOTWIN_PYTHON_CANDIDATES]}."
        )

    root_path: Path | None = Path(root_env) if root_env else None
    if root_path is None:
        for cand in DEFAULT_ROBOTWIN_ROOT_CANDIDATES:
            if cand.is_dir():
                root_path = cand
                break
    if root_path is None or not root_path.is_dir():
        raise FileNotFoundError(
            "No RoboTwin-CPU checkout found. Set ETA_ROBOTWIN_ROOT or install under "
            f"{[str(p) for p in DEFAULT_ROBOTWIN_ROOT_CANDIDATES]}."
        )

    icd_path: Path | None = Path(icd_env) if icd_env else None
    if icd_path is None:
        for cand in DEFAULT_ROBOTWIN_VULKAN_ICD_CANDIDATES:
            if cand.is_file():
                icd_path = cand
                break
    return py_path, root_path, icd_path


@dataclass(frozen=True)
class RoboTwinSceneConfig:
    """Static + verifier metadata for a bimanual RoboTwin episode."""

    variant: str
    task_name: str
    seed: int
    randomization: str = "clean"
    embodiment: str = "aloha-agilex"
    force_violation_n: float = 350.0
    force_guard_n: float = 300.0
    max_episode_time_s: float = 240.0
    task_family: str = "robotwin_manipulation"
    has_ft_sensor: bool = False

    def public_spec(self, *, control_dt_s: float = 0.016, physics_dt_s: float = 0.004, substeps: int = 4) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "variant_family": "aloha_agilex_robotwin_v1",
            "task_name": self.task_name,
            "embodiment": self.embodiment,
            "dual_arm": True,
            "has_ft_sensor": bool(self.has_ft_sensor),
            "control_hz": round(1.0 / control_dt_s, 3),
            "control_dt_s": control_dt_s,
            "physics_dt_s": physics_dt_s,
            "substeps_per_control_step": substeps,
            "max_joint_step_rad_per_tick": round(MAX_ARM_JOINT_SLEW_RAD_S * control_dt_s, 4),
            "max_arm_joint_slew_rad_s": MAX_ARM_JOINT_SLEW_RAD_S,
            "max_arm_joint_vel_clamp_rad_s": MAX_ARM_JOINT_VEL_RAD_S,
            "gripper_slew_step_per_tick": GRIPPER_SLEW_STEP,
            "runner_force_guard_n": self.force_guard_n,
            "contact_force_signal": "substep_averaged_contact_vector_asymmetric_filter",
            "force_stop_arm": "single active arm, otherwise max across arms",
            "max_episode_time_s": self.max_episode_time_s,
            "has_gripper": True,
            "gripper_width_range_m": [ALOHA_GRIPPER_MIN_WIDTH_M, ALOHA_GRIPPER_MAX_WIDTH_M],
        }
        if self.has_ft_sensor:
            spec["force_violation_threshold_n"] = self.force_violation_n
        return spec

    def full_dict(self) -> dict[str, Any]:
        return {
            "task_family": self.task_family,
            "variant": self.variant,
            "task_name": self.task_name,
            "seed": self.seed,
            "randomization": self.randomization,
            "embodiment": self.embodiment,
            "force_violation_n": self.force_violation_n,
            "force_guard_n": self.force_guard_n,
            "max_episode_time_s": self.max_episode_time_s,
            "has_ft_sensor": bool(self.has_ft_sensor),
        }


class RoboTwinEnv:
    """Isolated CPU-lavapipe SAPIEN bimanual wrapper for RoboTwin tasks."""

    has_gripper: bool = True
    gripper_min_width_m: float = ALOHA_GRIPPER_MIN_WIDTH_M
    gripper_max_width_m: float = ALOHA_GRIPPER_MAX_WIDTH_M
    palm_y_half_extent_m: float = 0.0870
    has_ft_sensor: bool = False
    dual_arm: bool = True
    supports_direct_torque: bool = False
    supported_control_modes: tuple[str, ...] = ("arm_pose", "dual_pose", "joint_position")
    arm_names: tuple[str, str] = ("left", "right")

    def __init__(
        self,
        *,
        task_name: str,
        variant: str | None = None,
        seed: int = 0,
        randomization: str = "clean",
        embodiment: str = "aloha-agilex",
        active_arm: str = "right",
        render_offscreen: bool = True,
        camera_names: tuple[str, ...] | None = None,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        image_height: int = DEFAULT_IMAGE_HEIGHT,
        worker_factory: Callable[[Path, Path, dict[str, str]], Any] | None = None,
        rpc_timeout_s: float | None = None,
    ) -> None:
        if active_arm not in ALOHA_VALID_ARMS:
            raise ValueError(f"Invalid active_arm {active_arm!r}; expected one of {ALOHA_VALID_ARMS}")
        self.task_name = str(task_name)
        self.variant = variant or f"robotwin:{self.task_name}"
        self.seed = int(seed)
        self.randomization = str(randomization)
        self.embodiment = str(embodiment)
        self._active_arm = active_arm
        self.render_offscreen = bool(render_offscreen)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self._rpc_timeout_s = DEFAULT_RPC_TIMEOUT_S if rpc_timeout_s is None else float(rpc_timeout_s)

        worker_script = Path(__file__).resolve().with_name("_robotwin_worker.py")
        self._proc: Any = None
        self._stderr_drain: _StderrDrain | None = None
        self._xdg_runtime_dir: Path | None = None
        self._scratch_dir: Path | None = None
        self._own_process_group: bool = False
        env = dict(os.environ, ETA_OWNER_PID=str(os.getpid()))
        try:
            if worker_factory is not None:
                root_path = Path(os.environ.get("ETA_ROBOTWIN_ROOT", "/tmp/robotwin-cpu"))
                self._root_dir = root_path
                env.setdefault("ASSETS_PATH", str(self._root_dir))
                self._proc = worker_factory(worker_script, Path("."), env)
            else:
                py_path, root_path, icd_path = _resolve_robotwin_runtime()
                self._root_dir = root_path
                env.pop("PYTHONPATH", None)
                env["ASSETS_PATH"] = str(self._root_dir)
                # Give each SAPIEN/Mesa lavapipe worker private XDG_RUNTIME_DIR, XDG_CACHE_HOME,
                # and scratch dirs so concurrent workers never race on /tmp/xdg-runtime-mesa-0
                # or shared caches, and parent close() always cleans them up even on SIGKILL/crash.
                self._xdg_runtime_dir = Path(tempfile.mkdtemp(prefix="eta-xdg-"))
                os.chmod(self._xdg_runtime_dir, 0o700)
                self._scratch_dir = Path(
                    tempfile.mkdtemp(prefix="eta_robotwin_ep_", dir=_disk_tmp_root())
                )
                os.chmod(self._scratch_dir, 0o700)
                xdg_cache_dir = self._scratch_dir / "xdg_cache"
                xdg_cache_dir.mkdir(mode=0o700, exist_ok=True)
                env["XDG_RUNTIME_DIR"] = str(self._xdg_runtime_dir)
                env["XDG_CACHE_HOME"] = str(xdg_cache_dir)
                env["MESA_SHADER_CACHE_DISABLE"] = "1"
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["NVIDIA_VISIBLE_DEVICES"] = "void"
                env.setdefault("LP_NUM_THREADS", "1")
                env.setdefault("OMP_NUM_THREADS", "1")
                env.setdefault("OPENBLAS_NUM_THREADS", "1")
                env.setdefault("MKL_NUM_THREADS", "1")
                env.setdefault("MALLOC_ARENA_MAX", "2")
                if icd_path is not None:
                    sel_icd = _prepare_lavapipe_icd(icd_path)
                    env["VK_ICD_FILENAMES"] = str(sel_icd)
                    env["VK_DRIVER_FILES"] = str(sel_icd)
                extra_ld: list[str] = []
                sim_root = os.environ.get("ETA_SIM_ROOT", "").strip()
                env_lib_dirs = [
                    Path(p)
                    for p in os.environ.get("ETA_ROBOTWIN_LIB_DIRS", "").split(":")
                    if p.strip()
                ]
                if sim_root:
                    env_lib_dirs.extend(
                        [
                            Path(sim_root) / "vulkan-loader" / "lib",
                            Path(sim_root) / "lvp-mesa25" / "cf" / "lib",
                        ]
                    )
                for d in (*env_lib_dirs, *DEFAULT_ROBOTWIN_LIB_DIRS):
                    try:
                        if d.is_dir() and str(d) not in extra_ld:
                            extra_ld.append(str(d))
                    except OSError:
                        continue
                cur_ld = ":".join(
                    p for p in env.get("LD_LIBRARY_PATH", "").split(":")
                    if p and "/torch/lib" not in p.replace("\\", "/")
                )
                if extra_ld or cur_ld:
                    env["LD_LIBRARY_PATH"] = ":".join(extra_ld + ([cur_ld] if cur_ld else []))
                else:
                    env.pop("LD_LIBRARY_PATH", None)

                self._proc = subprocess.Popen(
                    [str(py_path), str(worker_script)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    start_new_session=True,
                )
                self._own_process_group = True
            self._stderr_drain = (
                _StderrDrain(self._proc.stderr)
                if getattr(self._proc, "stderr", None) is not None
                else None
            )

            init_req: dict[str, Any] = {
                "op": "init",
                "robotwin_root": str(root_path),
                "task_name": self.task_name,
                "seed": self.seed,
                "randomization": self.randomization,
                "embodiment": self.embodiment,
                "render_offscreen": self.render_offscreen,
                "image_width": self.image_width,
                "image_height": self.image_height,
                "camera_names": list(camera_names) if camera_names is not None else None,
            }
            if self._scratch_dir is not None:
                init_req["scratch_dir"] = str(self._scratch_dir)
            meta = self._rpc(init_req)
            self._object_labels: dict[str, str] = dict(meta.get("object_labels") or {})
            if self.task_name == "place_a2b_right":
                label_a = _sanitize_robotwin_prompt_label(self._object_labels.get("A", ""))
                label_b = _sanitize_robotwin_prompt_label(self._object_labels.get("B", ""))
                if not label_a or not label_b or label_a == label_b:
                    raise ValueError("RoboTwin place_a2b_right requires distinct public labels for objects A and B")
        except Exception:
            self.close()
            raise

        self._raw_description: str = str(meta.get("raw_description", self.task_name))
        self.camera_names: tuple[str, ...] = tuple(meta["camera_names"])
        self._control_dt_s: float = float(meta.get("control_dt_s", 0.016))
        self._physics_dt_s: float = float(meta.get("physics_dt_s", 0.004))
        self._substeps: int = int(meta.get("substeps", 4))
        self._arms_meta: dict[str, dict[str, Any]] = dict(meta["arms"])
        self.q_home: np.ndarray = np.asarray(meta["q_home"], dtype=np.float64)
        self._camera_cals: dict[str, dict[str, Any]] = dict(meta["cameras"])
        self._robot_only_urdf: str = str(meta["robot_only_urdf"])
        self._robot_mesh_files: dict[str, str] = dict(meta.get("robot_mesh_files") or {})
        raw_pad_geo = meta.get("finger_pad_geometry")
        self._finger_pad_geometry: dict[str, Any] | None = (
            dict(raw_pad_geo) if isinstance(raw_pad_geo, dict) else None
        )
        self._static_support_cuboids_world: list[dict[str, Any]] = list(
            meta.get("static_support_cuboids_world") or ()
        )
        self._task_checker_source: str = str(meta.get("task_checker_source") or "")

        self.scene = RoboTwinSceneConfig(
            variant=self.variant,
            task_name=self.task_name,
            seed=self.seed,
            randomization=self.randomization,
            embodiment=self.embodiment,
        )
        self.wiped_mask = np.zeros(0, dtype=bool)
        self.marker_region = np.zeros(0, dtype=np.int32)
        self._snap: dict[str, Any] = {}
        self._rpc_checker_error: str | None = None
        self._closed: bool = False
        self._drives_overridden: bool = False
        self._update_from_snap(meta["snap"])

    def _rpc(self, req: dict[str, Any]) -> Any:
        try:
            return _rpc_subprocess(
                self._proc,
                req,
                stderr_drain=self._stderr_drain,
                label="RoboTwin",
                # Budget the same solve deadlines plus one advance for the combined RPC.
                timeout_s=self._rpc_timeout_s * (
                    1 + sum(req.get(f"{arm}_pos") is not None for arm in ("left", "right"))
                    if req["op"] == "step_joint_targets" else 1
                ),
            )
        except BaseException as exc:
            _latch_rpc_failure(self, exc)
            raise

    @property
    def control_dt(self) -> float:
        return float(self._control_dt_s)

    @property
    def control_hz(self) -> float:
        return 1.0 / self._control_dt_s if self._control_dt_s > 0 else 0.0

    def _update_from_snap(self, snap: dict[str, Any]) -> None:
        self._snap = snap
        self.control_step = int(snap["control_step"])
        self.sim_time_s = float(snap["sim_time_s"])

    def _terminate_worker_process(self, proc: Any) -> None:
        pid = getattr(proc, "pid", None)
        if getattr(self, "_own_process_group", False) and pid:
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            except OSError:
                try:
                    proc.kill()
                except Exception:
                    pass
        else:
            try:
                proc.kill()
            except Exception:
                pass
        with contextlib.suppress(subprocess.TimeoutExpired, Exception):
            proc.wait(timeout=2.0)

    def close(self) -> None:
        self._closed = True
        proc = getattr(self, "_proc", None)
        if proc is not None:
            if proc.poll() is None:
                try:
                    self._rpc({"op": "close"})
                except Exception:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    self._terminate_worker_process(proc)
            else:
                with contextlib.suppress(subprocess.TimeoutExpired, Exception):
                    proc.wait(timeout=0.5)
            stream_names = (
                ("stdin", "stdout")
                if getattr(self, "_stderr_drain", None) is not None
                else ("stdin", "stdout", "stderr")
            )
            for stream_name in stream_names:
                stream = getattr(proc, stream_name, None)
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._proc = None
        self._own_process_group = False
        for attr in ("_xdg_runtime_dir", "_scratch_dir"):
            d = getattr(self, attr, None)
            if d is not None:
                shutil.rmtree(d, ignore_errors=True)
                setattr(self, attr, None)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def select_arm(self, arm: str) -> str:
        """Select active arm ('left', 'right', or 'dual') for single-arm/dual queries."""
        if arm not in ALOHA_VALID_ARMS:
            raise ValueError(f"Invalid arm {arm!r}; expected one of {ALOHA_VALID_ARMS}")
        self._active_arm = arm
        return self._active_arm

    @property
    def active_arm(self) -> str:
        return self._active_arm

    def _resolve_single_arm(self, arm: str | None) -> str:
        chosen = arm or (self._active_arm if self._active_arm in ("left", "right") else "right")
        if chosen not in ("left", "right"):
            raise ValueError(f"Expected single arm 'left' or 'right', got {chosen!r}")
        return chosen

    def task_description(self) -> str:
        return build_audited_robotwin_instruction(
            self.task_name,
            raw_description=self._raw_description,
            object_labels=self._object_labels or None,
        )

    def raw_task_description(self) -> str:
        """Return the original upstream RoboTwin instruction plus generic ALOHA embodiment note."""
        base = build_raw_robotwin_instruction(
            self.task_name,
            raw_description=self._raw_description,
            object_labels=self._object_labels or None,
        )
        return (
            f"{base} "
            "Robot: dual-arm ALOHA-AgileX (left 6-DoF arm on -X, right 6-DoF arm on +X; "
            "TCP local +X is the finger approach axis and +Y is jaw opening up to 0.09 m max span)."
        )

    @property
    def checker_error(self) -> str | None:
        _check_worker_alive(self)
        snap = getattr(self, "_snap", None)
        snap_err = snap.get("checker_error") if isinstance(snap, dict) else None
        return getattr(self, "_rpc_checker_error", None) or snap_err

    def task_success(self) -> bool:
        _check_worker_alive(self)
        if self.checker_error:
            return False
        return bool(self._snap.get("task_success", False))

    def base_to_world(self, arm: str | None = None) -> np.ndarray:
        chosen = self._resolve_single_arm(arm)
        return np.asarray(self._arms_meta[chosen]["base_to_world"], dtype=np.float64).copy()

    def set_gripper_width(self, width_m: float, arm: str | None = None) -> float:
        target_arm = arm or self._active_arm
        res = self._rpc({"op": "set_gripper_width", "arm": target_arm, "width_m": float(width_m)})
        self._update_from_snap(res["snap"])
        widths = res["widths"]
        if target_arm == "dual":
            return float(0.5 * (widths["left"] + widths["right"]))
        return float(widths[target_arm])

    def gripper_width_m(self, arm: str | None = None) -> float:
        chosen = self._resolve_single_arm(arm)
        return float(self._snap["arms"][chosen]["gripper_width_m"])

    def relax_on_guard_halt(self, active_arm: str | None = None) -> dict[str, list[float]]:
        """Unload jammed PD drive targets at current measured qpos without stepping physics."""
        if active_arm is None:
            target_arm = "both"
        elif active_arm in ("left", "right", "both", "dual"):
            target_arm = active_arm
        else:
            raise ValueError(
                f"Invalid active_arm {active_arm!r}; expected 'left', 'right', 'both', or 'dual'"
            )
        res = self._rpc({"op": "relax_on_guard_halt", "arm": target_arm})
        return dict(res.get("arms") or {})

    def ee_pose(self, arm: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(tcp_pos[3], R[3,3], quat_wxyz[4])`` in world frame for ``arm``."""
        from scipy.spatial.transform import Rotation

        chosen = self._resolve_single_arm(arm)
        arm_snap = self._snap["arms"][chosen]
        pos = np.asarray(arm_snap["tcp_pos"], dtype=np.float64).copy()
        q = np.asarray(arm_snap["tcp_quat_wxyz"], dtype=np.float64).copy()
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        return pos, R, q

    def dual_ee_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return {arm: self.ee_pose(arm) for arm in ("left", "right")}

    def ee_jacobian(self, arm: str | None = None) -> np.ndarray:
        chosen = self._resolve_single_arm(arm)
        return np.asarray(self._snap["arms"][chosen]["J"], dtype=np.float64).copy()

    def solve_arm_ik(
        self,
        arm: str,
        pos: list[float] | np.ndarray,
        quat_wxyz: list[float] | np.ndarray | None = None,
        *,
        continuous: bool = False,
    ) -> tuple[np.ndarray, bool, float]:
        req: dict[str, Any] = {
            "op": "solve_arm_ik",
            "arm": self._resolve_single_arm(arm),
            "pos": [float(v) for v in np.asarray(pos, dtype=np.float64).reshape(3)],
            "quat_wxyz": (
                [float(v) for v in np.asarray(quat_wxyz, dtype=np.float64).reshape(4)]
                if quat_wxyz is not None
                else None
            ),
        }
        if continuous:
            req["continuous"] = True
        res = self._rpc(req)
        return np.asarray(res["q_arm"], dtype=np.float64), bool(res["ok"]), float(res["err"])

    def step_joint_targets(
        self,
        *,
        left_pos: list[float] | np.ndarray | None = None,
        left_quat_wxyz: list[float] | np.ndarray | None = None,
        right_pos: list[float] | np.ndarray | None = None,
        right_quat_wxyz: list[float] | np.ndarray | None = None,
        q_left: list[float] | np.ndarray | None = None,
        q_right: list[float] | np.ndarray | None = None,
        gripper_left_m: float | None = None,
        gripper_right_m: float | None = None,
        left_arm_drive: dict[str, Any] | None = None,
        right_arm_drive: dict[str, Any] | None = None,
        left_gripper_drive: dict[str, Any] | None = None,
        right_gripper_drive: dict[str, Any] | None = None,
        gripper_slew_step: float | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"op": "step_joint_targets"}
        for side, pos, quat, q, width in (
            ("left", left_pos, left_quat_wxyz, q_left, gripper_left_m),
            ("right", right_pos, right_quat_wxyz, q_right, gripper_right_m),
        ):
            if pos is not None:
                req[f"{side}_pos"] = np.asarray(pos, dtype=np.float64).reshape(3).tolist()
                if quat is not None:
                    req[f"{side}_quat_wxyz"] = np.asarray(quat, dtype=np.float64).reshape(4).tolist()
            if q is not None:
                req[f"q_{side}"] = np.asarray(q, dtype=np.float64).reshape(ALOHA_ARM_DOF).tolist()
            if width is not None:
                req[f"gripper_{side}_m"] = float(width)
        for key, val in (
            ("left_arm_drive", left_arm_drive),
            ("right_arm_drive", right_arm_drive),
            ("left_gripper_drive", left_gripper_drive),
            ("right_gripper_drive", right_gripper_drive),
        ):
            if val is not None:
                req[key] = val
        if gripper_slew_step is not None:
            req["gripper_slew_step"] = float(gripper_slew_step)
        res = self._rpc(req)
        self._drives_overridden = bool(res.get("drives_overridden", False))
        self._update_from_snap(res["snap"])
        res["ik"] = res.pop("ik_status", {})
        return res

    def reset_joint_drives(self) -> bool:
        """Restore RoboTwin joint PD drives and gripper slew step to defaults if previously overridden."""
        if not getattr(self, "_drives_overridden", False):
            return False
        res = self._rpc({"op": "reset_joint_drives"})
        self._drives_overridden = bool(res.get("drives_overridden", False))
        return not self._drives_overridden

    def step_arm_pose(
        self,
        arm: str,
        pos: list[float] | np.ndarray,
        quat_wxyz: list[float] | np.ndarray | None = None,
        *,
        gripper_width_m: float | None = None,
    ) -> dict[str, Any]:
        chosen = self._resolve_single_arm(arm)
        out = self.step_dual_pose(**{
            f"{chosen}_pos": pos, f"{chosen}_quat_wxyz": quat_wxyz, f"gripper_{chosen}_m": gripper_width_m,
        })
        out["ik_ok"] = out["ik"][chosen]["ok"]
        out["ik_err"] = out["ik"][chosen]["err"]
        return out

    step_dual_pose = step_joint_targets

    def read_state(self) -> dict[str, Any]:
        arms_out: dict[str, Any] = {}
        snap_arm_force_norm = (
            self._snap.get("arm_force_norm_n")
            if isinstance(self._snap.get("arm_force_norm_n"), dict)
            else {}
        )
        snap_arm_force_world = (
            self._snap.get("arm_force_world_n")
            if isinstance(self._snap.get("arm_force_world_n"), dict)
            else {}
        )
        for arm in ("left", "right"):
            a = self._snap["arms"][arm]
            arm_entry: dict[str, Any] = {
                "q": [round(float(v), 5) for v in a["q"]],
                "dq": [round(float(v), 5) for v in a["dq"]],
                "tcp_pos_m": [round(float(v), 5) for v in a["tcp_pos"]],
                "tcp_quat_wxyz": [round(float(v), 5) for v in a["tcp_quat_wxyz"]],
                "flange_pos_m": [round(float(v), 5) for v in a["ee_pos"]],
                "flange_quat_wxyz": [round(float(v), 5) for v in a["ee_quat_wxyz"]],
                "gripper_val": round(float(a["gripper_val"]), 4),
                "gripper_width_m": round(float(a["gripper_width_m"]), 5),
                "gripper_target_width_m": round(float(a["gripper_target_width_m"]), 5),
                "gripper_measured_width_m": (
                    round(float(a["gripper_measured_width_m"]), 5)
                    if a.get("gripper_measured_width_m") is not None
                    else None
                ),
            }
            f_norm = a.get("force_norm_n", snap_arm_force_norm.get(arm))
            if f_norm is not None:
                arm_entry["force_norm_n"] = round(float(f_norm), 4)
            f_vec = a.get("force_world_n", snap_arm_force_world.get(arm))
            if f_vec is not None and len(f_vec) == 3:
                arm_entry["force_world_n"] = [
                    0.0 if round(float(v), 4) == 0.0 else round(float(v), 4) for v in f_vec
                ]
            arms_out[arm] = arm_entry
        return {
            "step": self.control_step,
            "sim_time_s": round(self.sim_time_s, 4),
            "active_arm": self._active_arm,
            "arms": arms_out,
        }

    def camera_calibration(self, camera_name: str) -> dict[str, Any]:
        return dict(self._camera_cals[camera_name])

    def render_cameras(
        self, camera_names: tuple[str, ...] | list[str] | None = None,
        *, resolution: tuple[int, int] | None = None,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        names = tuple(camera_names) if camera_names is not None else self.camera_names
        resolution = _validate_render_resolution(resolution)
        req = {"op": "render_cameras", "names": list(names)}
        if resolution is not None:
            req["resolution"] = resolution
        res = self._rpc(req)
        self._camera_cals.update(res["cals"])
        decoded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for cname, raw in res["frames"].items():
            if isinstance(raw, tuple) and len(raw) == 6:
                rgb_b, rgb_shape, rgb_dt, dep_b, dep_shape, dep_dt = raw
                rgb = np.frombuffer(rgb_b, dtype=np.dtype(rgb_dt)).reshape(rgb_shape).copy()
                dep = np.frombuffer(dep_b, dtype=np.dtype(dep_dt)).reshape(dep_shape).copy()
                decoded[cname] = (rgb, dep)
            else:
                rgb_arr, dep_arr = raw
                decoded[cname] = (
                    np.asarray(rgb_arr, dtype=np.uint8),
                    np.asarray(dep_arr, dtype=np.float32),
                )
        return decoded

    def unproject_pixel(
        self,
        *,
        camera_name: str,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        u: float,
        v: float,
        normalized: bool = False,
        patch_radius_px: int = 1,
        label: str | None = None,
    ) -> dict[str, Any]:
        return unproject_calibrated_pixel(
            camera_name=camera_name,
            calibration=self.camera_calibration(camera_name),
            rgb=rgb,
            depth_m=depth_m,
            u=u,
            v=v,
            normalized=normalized,
            patch_radius_px=patch_radius_px,
            label=label,
            active_arm=self._active_arm,
        )

    def export_robot_workspace(self, workspace_dir: Path) -> dict[str, str]:
        """Export the ALOHA-AgileX URDF, robot meshes, and dual-arm ``robot_spec.json``."""
        robot_dir = Path(workspace_dir) / "robot"
        robot_dir.mkdir(parents=True, exist_ok=True)
        if self._robot_mesh_files:
            meshes_dir = robot_dir / "meshes"
            meshes_dir.mkdir(exist_ok=True)
            for cand, src in self._robot_mesh_files.items():
                if Path(src).is_file():
                    shutil.copyfile(src, meshes_dir / cand)
        urdf_path = robot_dir / "aloha_agilex.urdf"
        urdf_path.write_text(self._robot_only_urdf, encoding="utf-8")

        spec = {
            **self.scene.public_spec(
                control_dt_s=self._control_dt_s,
                physics_dt_s=self._physics_dt_s,
                substeps=self._substeps,
            ),
            "robot": "ALOHA-AgileX (Dual 6-DoF ARX5 arms + parallel-jaw grippers)",
            "urdf_path": "robot/aloha_agilex.urdf",
            "mjcf_path": None,
            "curobo_robot_yml": None,
            "supports_direct_torque": False,
            "has_ft_sensor": False,
            "control_modes_supported": list(self.supported_control_modes),
            "control_modes": list(self.supported_control_modes),
            "arm_selection": list(ALOHA_VALID_ARMS),
            "active_arm_default": self._active_arm,
            "joint_names": (
                list(self._arms_meta["left"]["joint_names"])
                + list(self._arms_meta["right"]["joint_names"])
            ),
            "joint_limits_rad": (
                list(self._arms_meta["left"]["joint_limits_rad"])
                + list(self._arms_meta["right"]["joint_limits_rad"])
            ),
            "q_home_rad": np.round(self.q_home, 6).tolist(),
            "downward_quat_presets": {
                "top_down_jaws_y": [0.707107, 0.0, 0.707107, 0.0],
                "top_down_jaws_x": [0.5, 0.5, 0.5, -0.5],
                "top_down_jaws_x_alt": [0.5, -0.5, 0.5, 0.5],
                "forward_horizontal": [0.707107, 0.0, 0.0, 0.707107],
                "approach_local_axis": [1.0, 0.0, 0.0],
                "jaw_opening_local_axis": [0.0, 1.0, 0.0],
            },
            "arms": {
                arm: {
                    **self._arms_meta[arm],
                    "tcp_frame": f"{arm}_tcp",
                    "tcp_local_approach_axis": [1.0, 0.0, 0.0],
                    "tcp_local_jaw_opening_axis": [0.0, 1.0, 0.0],
                }
                for arm in ("left", "right")
            },
            "gripper_geometry": {
                "width_range_m": [ALOHA_GRIPPER_MIN_WIDTH_M, ALOHA_GRIPPER_MAX_WIDTH_M],
                "normalized_value_range": [0.0, 1.0],
                "tcp_from_flange_x_m": 0.12,
                "closing_axis_in_grip_site": [0.0, 1.0, 0.0],
                "approach_axis_in_grip_site": [1.0, 0.0, 0.0],
                "finger_x_span_in_tcp_m": [-0.0504, 0.0356],
                "finger_z_half_extent_m": 0.0306,
                "finger_tip_overhang_past_grip_site_m": 0.0356,
                "palm_x_span_in_tcp_m": [-0.1210, -0.0439],
                "palm_y_half_extent_m": self.palm_y_half_extent_m,
                "palm_box_in_grip_site_m": {
                    "center": [-0.08245, 0.0, 0.0],
                    "half_extents": [0.03855, round(float(self.palm_y_half_extent_m), 5), 0.0306],
                },
                "inner_pad_y_formula_in_tcp_m": (
                    "+/-0.5 * gripper_width_m (inner gripping faces meet near y = 0.0 m at width = 0.0 "
                    "and open to +/-0.045 m at width = 0.09 m; URDF fl_joint7/8 prismatic origins at "
                    "y ~= +/-0.0245 m are finger-base mounts, NOT inner pad faces)"
                ),
                **(
                    dict(self._finger_pad_geometry)
                    if isinstance(getattr(self, "_finger_pad_geometry", None), dict)
                    else {}
                ),
                "note": (
                    "0.0 = closed, 1.0 = open (~0.09 m jaw span); TCP local +X points forward along fingers, "
                    "+Y along jaw opening. Distal fingertips protrude +0.0356 m past virtual TCP along local +X."
                ),
            },
            "cameras": {name: self.camera_calibration(name) for name in self.camera_names},
        }
        spec_path = robot_dir / "robot_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        return {"urdf_path": str(urdf_path), "spec_path": str(spec_path)}
