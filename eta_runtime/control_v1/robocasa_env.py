"""Stage 2 RoboCasa365 PandaOmron (stationary-base) adapter for control_v1.

Bridges RoboCasa365 kitchen manipulation tasks behind the exact same 100 Hz direct-torque
+ wrist F/T + calibrated RGB-D ``observe(point_queries=...)`` + robot-only workspace
interface as ``RobosuitePandaEnv`` and ``LiberoPandaEnv``.

Architecture:
* Spawns ``_robocasa_worker.py`` in the RoboCasa Python interpreter (``robosuite 1.5.x``
  + ``robocasa``), keeping the parent RL / MCP runtime cleanly isolated.
* Holds the PandaOmron mobile base (forward/side/yaw) and prismatic torso stationary at
  their spawned pose on stationary-base-reachable tasks, while exposing direct 100 Hz
  torque control on ``robot0_torq_j1..j7`` and position-servo control on the 2
  PandaGripper fingers (``[0.0, 0.08] m``).
* Exports a robot-only MJCF (``nq == 9``, ``nu == 9``, zero scene geoms, mobile-base DoFs
  baked statically into the robot mount) and static ``robot_spec.json`` (zero scene
  coordinate leaks).
* Applies audited, ambiguity-free ``_check_success()``-grounded instructions via
  ``ROBOCASA_AUDITED_CLARIFICATIONS`` and ``build_audited_robocasa_instruction(...)``.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

_EGL_DEVICE_RR = itertools.count()

import numpy as np

from ._subprocess_env import DEFAULT_RPC_TIMEOUT_S, _StderrDrain, _rpc_subprocess
from ._subprocess_env import (
    SubprocessMujocoControlEnv,
    _check_worker_alive,
    _contact_force_safety_note,
    _latch_rpc_failure,
)
from .robosuite_env import (
    GRIPPER_MAX_WIDTH_M,
    GRIPPER_MIN_WIDTH_M,
    ManipulationSceneConfig,
    PANDA_HAND_TO_GRIP_SITE_TRANSFORM,
)
from .wipe_env import (
    CONTROL_DT,
    CONTROL_HZ,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    PANDA_TORQUE_LIMITS,
)

# Default GPFS paths on cluster; override via ETA_ROBOCASA_PYTHON.
DEFAULT_ROBOCASA_PYTHON_CANDIDATES: tuple[Path, ...] = (
)
DEFAULT_EXTRA_LIB_DIRS: tuple[Path, ...] = (
)

# Curated tier of stationary-base-reachable RoboCasa tasks ready for RL training/eval.
# Verified empirically against PandaOmron spawn poses + 0.855 m Panda arm reach envelope.
ROBOCASA_CURATED_TASKS: tuple[str, ...] = (
    # Blender & countertop appliances
    "OpenBlenderLid",
    "CloseBlenderLid",
    "TurnOnBlender",
    "OpenElectricKettleLid",
    "CloseElectricKettleLid",
    "TurnOnElectricKettle",
    "OpenStandMixerHead",
    "CloseStandMixerHead",
    "TurnOnToaster",
    # Coffee station
    "CoffeeSetupMug",
    "CoffeeServeMug",
    "StartCoffeeMachine",
    # Stove & sink controls
    "TurnOnStove",
    "TurnOffStove",
    "LowerHeat",
    "TurnOnSinkFaucet",
    "TurnOffSinkFaucet",
    "TurnSinkSpout",
    "AdjustWaterTemperature",
    # Microwave & toaster oven
    "OpenMicrowave",
    "CloseMicrowave",
    "TurnOnMicrowave",
    "TurnOffMicrowave",
    "OpenToasterOvenDoor",
    "CloseToasterOvenDoor",
    "TurnOnToasterOven",
    "AdjustToasterOvenTemperature",
    "SlideToasterOvenRack",
    # Stationary Pick-and-Place & tabletop manipulation
    "PickPlaceCabinetToCounter",
    "PickPlaceCounterToDrawer",
    "PickPlaceDrawerToCounter",
    "PickPlaceCounterToSink",
    "PickPlaceSinkToCounter",
    "PickPlaceMicrowaveToCounter",
    "PickPlaceCounterToStove",
    "PickPlaceStoveToCounter",
    "PickPlaceCounterToBlender",
    "PickPlaceCounterToStandMixer",
    "PickPlaceToasterToCounter",
    "PickPlaceCounterToToasterOven",
    "PickPlaceToasterOvenToCounter",
    "CheesyBread",
    "MakeIcedCoffee",
    "PackDessert",
)

# Tasks that require mobile-base navigation or whole-body/torso motion beyond fixed-base Panda reach.
ROBOCASA_MOBILE_BASE_TASKS: tuple[str, ...] = (
    "NavigateKitchen",
    "OpenDoor",
    "CloseDoor",
    "OpenDrawer",
    "CloseDrawer",
    "OpenCabinet",
    "CloseCabinet",
    "OpenFridge",
    "CloseFridge",
    "OpenFridgeDrawer",
    "CloseFridgeDrawer",
    "OpenDropDownDoor",
    "CloseDropDownDoor",
    "OpenOven",
    "CloseOven",
    "PreheatOven",
    "SlideOvenRack",
    "OpenDishwasher",
    "CloseDishwasher",
    "SlideDishwasherRack",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToMicrowave",
    "PickPlaceCounterToOven",
    "PickPlaceFridgeShelfToDrawer",
    "PickPlaceFridgeDrawerToShelf",
)

_SINK_LEVER_AXES = (
    "The faucet has a single 2-DoF side-mounted lever controlling both flow and temperature: "
    "tilting it outward away from the faucet body opens water flow "
    "(0 to 0.50 rad; ON when 0.40 < q mod 2*pi < pi rad, >80% of full outward travel; joint friction resists light pushes) "
    "and swinging it along the basin-to-rear direction adjusts temperature."
)

_STAND_MIXER_HEAD_NOTE = (
    "Note: the tilt-head is a heavy hinged assembly (~3-4 kg) with joint friction; "
    "built-in OSC force limits may saturate."
)

# Tasks whose native get_ep_meta()["lang"] contains typos or can be safely replaced verbatim,
# vs tasks whose raw language contains seed-sampled nouns/burners/sides that must be preserved.
_VERBATIM_REPLACEMENT_TASKS: dict[str, str] = {
    "OpenBlenderLid": (
        "Remove the blender lid and place it on the countertop. Finish with the right gripper site > 15 cm in 3D "
        "from the lid body origin."
    ),
    "CloseBlenderLid": (
        "Seat the lid level over the blender jar rim (body origin < 4 cm 3D distance from the seated lid position "
        "and < 7 deg independent roll and pitch). Finish with the right gripper site > 15 cm in 3D from the lid body origin."
    ),
    "TurnOnBlender": (
        "Locate the small power button on the front base of the blender (distinct from any larger "
        "speed dial), press it, and release contact off the button so it latches ON on a falling "
        "contact edge (the lid must remain seated upright on the jar). Note: the blender provides "
        "no reliable visual ON indicator in simulation."
    ),
    "TurnOnMicrowave": (
        "On the microwave's right-side control panel, press the rigid start button (which has no mechanical travel "
        "and latches ON upon exclusive contact without touching the stop button). At submission, the door must be "
        "closed. Finish with the right gripper site > 15 cm in 3D from the start button center. Note: the panel "
        "clock display stays unchanged in simulation; the target microwave has a windowed door and right-side "
        "keypad (not a countertop toaster oven)."
    ),
    "TurnOffMicrowave": (
        "On the microwave's right-side control panel, press the rigid stop button (which has no mechanical travel "
        "and latches OFF upon exclusive contact without touching the start button). Finish with the right gripper "
        "site > 15 cm in 3D from the stop button center. Note: the panel clock display stays unchanged in "
        "simulation; the target microwave has a windowed door and right-side keypad (not a countertop toaster "
        "oven)."
    ),
    "LowerHeat": (
        "Identify which stove burner holds the kettle, locate its corresponding rotary stove knob, "
        "and turn that knob partway down into the LOW-to-MEDIUM heat band "
        "(0.35 rad <= (q mod 2*pi) < ~1.40 rad (~80 deg)); do NOT turn it all the way OFF."
    ),
    "StartCoffeeMachine": (
        "Locate the physical start/brew button on the coffee machine, press it until the coffee machine switches "
        "ON. Finish with the right gripper site > 15 cm in 3D from each start button center."
    ),
    "TurnOnElectricKettle": (
        "Locate the power switch lever near the lower base/under-handle of the electric kettle "
        "(distinct from the top lid-release button) and actuate it to >= 95% travel until the "
        "kettle latches ON."
    ),
    "OpenElectricKettleLid": (
        "Locate the lid-release button on the electric kettle handle/lid and press it until the "
        "hinged lid opens (>= 95% open)."
    ),
    "CloseElectricKettleLid": (
        "Close the hinged lid of the electric kettle until it is <= 1% from closed. "
        "Note: the lid starts near-vertical (~78-90 deg open), and above 90% open the simulation fixture "
        "automatically springs it back toward 100% open unless pushed past < 90% (see robot/task_checker.py)."
    ),
    "OpenStandMixerHead": (
        "Raise the tilt-head of the stand mixer until > 99% open. " + _STAND_MIXER_HEAD_NOTE
    ),
    "CloseStandMixerHead": (
        "Close the tilt-head of the stand mixer until < 1% from closed. " + _STAND_MIXER_HEAD_NOTE
    ),
    "TurnOnToaster": (
        "Push the toast carriage lever for the slot holding the bread down to >= 90% travel "
        "so the bread slot is ON at submission. "
        "Note: joint damping can hold the lever visually near the bottom (~85%) without latching >= 90%, "
        "so press all the way to the mechanical bottom stop and submit promptly (the ON latch auto-releases after 25 s of sim time; see robot/task_checker.py)."
    ),
    "OpenToasterOvenDoor": (
        "Pull the front door of the toaster oven open until >= 90% open. "
        "Note: the door is bottom-hinged (pulls downward across ~101 deg of travel), so >= 90% open requires pulling it down to >= ~91 deg (nearly horizontal at the bottom stop)."
    ),
    "CloseToasterOvenDoor": (
        "Close the front door of the toaster oven until <= 0.5% from closed."
    ),
    "TurnOnToasterOven": (
        "Identify the timer rotary dial (distinct from the temperature dial) on the toaster oven "
        "front panel and turn it to >= 10% of its normalized range so the timer is ON at submission."
    ),
    "TurnOnSinkFaucet": (
        _SINK_LEVER_AXES
        + " Turn the flow on so water is running at submission (running water renders as a continuous stream from spout to basin)."
    ),
    "TurnOffSinkFaucet": (
        _SINK_LEVER_AXES
        + " Return the sink faucet's side-mounted water-flow lever to the OFF range "
        "(q mod 2*pi <= 0.40 rad or q mod 2*pi >= pi rad). "
        "Push firmly toward q = 0, release and retract, then visually re-confirm the water stream stays off "
        "(the passive lever can relax back across the 0.40 rad boundary if stopped right at the edge)."
    ),
    "PreheatOven": (
        "Locate the oven temperature knob and turn it to >= 25% of its range to preheat the oven."
    ),
    "CheesyBread": (
        "Place the wedge of cheese on and touching the slice of bread (keeping the bread on its cutting "
        "board/container). Finish with the right gripper site > 25 cm in 3D from the cheese body origin."
    ),
    "MakeIcedCoffee": (
        "Place either ice cube inside the coffee cup in physical contact with it. Finish with the right gripper "
        "site > 15 cm in 3D from both ice cube body origins."
    ),
}

# Audited _check_success() clarifications per RoboCasa task (zero ground-truth coordinates leaked).
_FINISH_TARGET_CLEAR_25CM = (
    " Finish with the right gripper site > 25 cm in 3D from the target object's body origin."
)

ROBOCASA_AUDITED_CLARIFICATIONS: dict[str, str] = {
    **_VERBATIM_REPLACEMENT_TASKS,
    "OpenCabinet": (
        "Open ALL doors on the target cabinet until every door reaches >= 90% open."
    ),
    "CloseCabinet": (
        "Close ALL doors on the target cabinet until every door is <= 0.5% from closed."
    ),
    "OpenMicrowave": (
        "Open the microwave door until >= 90% of its full hinge travel from fully closed "
        "(total hinge travel varies across microwave models and can exceed 90 deg, so swing the door close "
        "to its full open stop; evaluated at submit)."
    ),
    "CloseMicrowave": (
        "Close the microwave door until <= 0.5% of its full hinge travel from the fully closed stop "
        "(aligned with the fixed microwave housing, evaluated at submit)."
    ),
    "OpenDrawer": (
        "Open the specified drawer until >= 95% extended."
    ),
    "CloseDrawer": (
        "Close the specified drawer until <= 5% from closed."
    ),
    "TurnOnStove": (
        "Identify the rotary knob mapped to the named burner and rotate it into the ON range "
        "(0.35 rad <= abs(q) <= 2*pi - 0.35 rad, ~20 deg from OFF within one revolution). "
        "On gas burners, the named burner shows a flame when it is ON; electric/glass-top burners have no visible flame (judge by knob angle)."
    ),
    "FryingPanAdjustment": (
        "Place the pan in contact with the stove on a different burner (pan body origin < 8 cm in XY from burner "
        "center; note: on a long-handled pan, the body origin is the full pan+handle bounding-box center—shifted "
        "toward the handle by roughly half the handle length (~5-8 cm) relative to the circular pan disc center—"
        "so do NOT center only the circular disc on the burner; instead align the pan+handle midpoint over the "
        "burner by shifting the circular disc ~5-8 cm away from the handle side, placing the disc-to-handle "
        "junction near the burner center) and rotate that burner's rotary knob into the ON range (0.35 rad <= "
        "(q mod 2*pi) <= 2*pi - 0.35 rad; gas burners show a flame when ON, electric/glass-top burners do not)."
    ),
    "TurnOffStove": (
        "Identify the rotary knob mapped to the named burner and return it into the OFF range "
        "((q mod 2*pi) < 0.35 rad or > 2*pi - 0.35 rad; 0 rad is OFF). "
        "On gas burners, the named burner's flame extinguishes when it is OFF; electric/glass-top burners have no visible flame (judge by knob angle)."
    ),
    "TurnSinkSpout": (
        "Swing the swiveling sink spout (distinct from the flow lever) so its final direction is >= 30 deg "
        "(pi/6 rad) from straight-ahead over the basin toward the requested left or right side "
        "(defined facing the sink from the counter front)."
    ),
    "AdjustWaterTemperature": _SINK_LEVER_AXES + (
        " The flowing stream is blue at COLD (<= 0.40 normalized, away from the basin), red at "
        "HOT (>= 0.60 normalized, toward the basin), and amber between those bands."
    ),
    "AdjustToasterOvenTemperature": (
        "Turn the toaster oven temperature dial by at least 15% of its full range in the requested "
        "increase or decrease direction."
    ),
    "SlideToasterOvenRack": (
        "Slide the interior sliding rack or tray along its horizontal rails (not the open front door) "
        "until {direction}."
    ),
    "CoffeeSetupMug": (
        "Place the mug with its origin within < 4 cm XY and < 10 cm vertical distance of the coffee machine "
        "pouring site. Finish with the right gripper site > 25 cm in 3D from the mug body origin."
    ),
    "CoffeeServeMug": (
        "Place the mug in physical contact with the kitchen counter next to the coffee machine. Finish with the "
        "right gripper site > 25 cm in 3D from the mug body origin."
    ),
    "PickPlaceCounterToCabinet": "Place the target object inside the open cabinet interior." + _FINISH_TARGET_CLEAR_25CM,
    "PickPlaceCabinetToCounter": "Place the target object from the cabinet onto the counter." + _FINISH_TARGET_CLEAR_25CM,
    "PickPlaceCounterToDrawer": (
        "Place the target object inside the open drawer with zero counter contact." + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceDrawerToCounter": (
        "Move the target object from the drawer onto the counter (counter contact required)." + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceCounterToSink": "Place the target object inside the sink." + _FINISH_TARGET_CLEAR_25CM,
    "PickPlaceSinkToCounter": (
        "Move the target object from the sink so it is touching the specified container, with its XY origin < 70% "
        "of the container's horizontal radius from center. Keep the container in contact with the counter."
        + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceCounterToMicrowave": (
        "Place the target object inside the open microwave in physical contact with the plate/container resting "
        "inside the microwave." + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceMicrowaveToCounter": (
        "Move the object from the open microwave so it is touching the counter container, with its XY origin < 70% "
        "of the container's horizontal radius from center. Finish with the right gripper site > 25 cm in 3D from "
        "the object's body origin."
    ),
    "PickPlaceCounterToStove": (
        "Place the target object in contact with the cookware on the stove, with their body origins < 7 cm apart "
        "in XY." + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceStoveToCounter": (
        "Move the target object from the stove into contact with the specified counter container, with their body "
        "origins < 7 cm apart in XY." + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceCounterToBlender": (
        "Place the target object so the whole object fits inside the blender jar." + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceCounterToStandMixer": (
        "Place the target object so the whole object fits in the lower half of the stand mixer mixing bowl."
        + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceToasterToCounter": (
        "Move the bread from the toaster slot so it is touching the counter plate, with its XY origin < 70% of the "
        "plate's horizontal radius from center. Finish with the right gripper site > 25 cm in 3D from the bread "
        "body origin."
    ),
    "PickPlaceCounterToToasterOven": (
        "Place the target object onto the specified toaster oven rack or tray." + _FINISH_TARGET_CLEAR_25CM
    ),
    "PickPlaceCounterToOven": (
        "Place the item inside the oven tray (oven_tray) with the tray resting in contact with the specified oven "
        "rack. Finish with the right gripper site > 25 cm in 3D from the item's body origin."
    ),
    "PickPlaceToasterOvenToCounter": (
        "Move the bread from the specified toaster oven rack or tray so it is touching the plate, with its XY "
        "origin < 70% of the plate's horizontal radius from center. Keep the plate in contact with the counter. "
        "Finish with the right gripper site > 25 cm in 3D from the bread body origin."
    ),
    "PackDessert": (
        "Place the dessert item centered in and touching the tupperware, with the cooked food still inside. Finish "
        "with the right gripper site > 25 cm in 3D from the dessert body origin."
    ),
    "AddIceCubes": (
        "Place every spawned ice cube inside the blender. Finish with the right gripper site > 25 cm in 3D from "
        "each ice cube body origin."
    ),
    "ClearCuttingBoard": (
        "Move the non-vegetable item (which starts on the cutting board) off the cutting board, place both "
        "vegetables onto and touching the cutting board with each XY origin < 70% of the board's horizontal radius "
        "from center. Finish with the right gripper site > 25 cm in 3D from the cutting board body origin."
    ),
    "HeatMug": (
        "Place the mug inside the microwave, close the microwave door (<= 0.5% from closed). Finish with the right "
        "gripper site > 25 cm in 3D from the mug body origin."
    ),
}


def resolve_robocasa_variant(variant: str) -> str | None:
    """Parse ``robocasa:<TaskName>`` and return ``<TaskName>``, or ``None`` if not RoboCasa."""
    raw = variant.strip()
    if not raw.startswith("robocasa:"):
        return None
    task_name = raw.split(":", 1)[1].strip()
    if not task_name:
        raise ValueError(f"Invalid RoboCasa variant {variant!r}; expected 'robocasa:<TaskName>'")
    return task_name


def classify_robocasa_task(
    task_name: str,
) -> Literal["stationary_reachable", "mobile_base_required", "composite_verify_reachability"]:
    """Classify a RoboCasa task by whether a stationary PandaOmron base suffices."""
    if task_name in ROBOCASA_CURATED_TASKS:
        return "stationary_reachable"
    if task_name in ROBOCASA_MOBILE_BASE_TASKS:
        return "mobile_base_required"
    return "composite_verify_reachability"


def is_stationary_reachable_task(task_name: str) -> bool:
    """Return True iff ``task_name`` is in the audited stationary-base-reachable curated tier."""
    return task_name in ROBOCASA_CURATED_TASKS


def _sanitize_stove_dial_label(val: str) -> str:
    """Allowlist clean alphabetic dial labels (zero digits, paths, or coordinates)."""
    txt = re.sub(r"[-_]+", " ", str(val or "").strip().lower())
    txt = re.sub(r"\s+", " ", txt).strip()
    if txt and len(txt) <= 32 and re.fullmatch(r"[a-z]+(?: [a-z]+){0,4}", txt):
        return txt
    return ""


def _resolve_robocasa_raw_task_language(meta: Mapping[str, Any]) -> str:
    """Resolve unmodified upstream RoboCasa ``ep_meta['lang']`` even on legacy worker metadata."""
    if "raw_task_language" in meta and meta.get("raw_task_language") is not None:
        return str(meta["raw_task_language"]).strip()
    return re.sub(
        r"\s+Target (?:toaster oven receptacle|rack level): [^.]+\.$",
        "",
        str(meta.get("task_language") or "").strip(),
    ).strip()


def build_audited_robocasa_instruction(
    *,
    task_name: str,
    raw_language: str,
    stove_dial_layout: Sequence[str] | None = None,
    slide_direction: str | None = None,
) -> str:
    """Build an audited, ambiguity-free public instruction from RoboCasa task + ``ep_meta['lang']``.

    Preserves seed-specific object/burner/direction nouns in ``raw_language`` whenever the
    task randomizes target nouns/sides, fixes upstream typos/omissions via
    ``ROBOCASA_AUDITED_CLARIFICATIONS``, and adds public manipulation guidance—never leaking
    privileged 3D scene coordinates or internal simulator state.
    """
    clean_raw = raw_language.strip().rstrip(".") + "." if raw_language.strip() else f"Complete {task_name}."
    clarification = ROBOCASA_AUDITED_CLARIFICATIONS.get(task_name)
    if task_name == "SlideToasterOvenRack" and clarification:
        dir_key = (slide_direction or "").strip().lower()
        if dir_key not in ("in", "out"):
            first_clause_tokens = clean_raw.split(".", 1)[0].lower().split()
            dir_key = first_clause_tokens[-1] if first_clause_tokens else ""
        direction = {
            "out": ">= 95% pulled out",
            "in": (
                "<= 5% of its total slide travel remaining extended "
                "(measured to the recessed interior rail stop, deeper than the oven front face; "
                "stopping flush with the oven front face or letting the palm stall on the frame "
                "leaves >5% extended, so push the rack bar inward until it reaches the rear rail stop)"
            ),
        }.get(dir_key)
        clarification = clarification.format(
            direction=direction or ">= 95% pulled out (or <= 5% of its total slide travel remaining extended)"
        )

    if task_name in _VERBATIM_REPLACEMENT_TASKS and clarification is not None:
        base = clarification
    elif clarification is not None:
        base = f"{clean_raw} {clarification}"
    else:
        base = clean_raw

    notes: list[str] = []
    if task_name in ("TurnOnStove", "TurnOffStove", "LowerHeat", "FryingPanAdjustment") and stove_dial_layout:
        clean_dials = [
            lbl for lbl in (_sanitize_stove_dial_label(x) for x in stove_dial_layout) if lbl
        ]
        if clean_dials:
            notes.append(
                f"Left-to-right stove panel dial sequence (facing the stove): {', '.join(clean_dials)}."
            )
    if task_name in ROBOCASA_MOBILE_BASE_TASKS:
        notes.append(
            "[Note: the PandaOmron mobile base is held stationary in this control_v1 profile.]"
        )

    suffix = (" " + " ".join(notes)) if notes else ""
    return f"[robocasa:{task_name}] {base}{suffix}"


def _resolve_robocasa_runtime() -> Path:
    py_env = os.environ.get("ETA_ROBOCASA_PYTHON")
    py_path: Path | None = Path(py_env) if py_env else None
    if py_path is None:
        for cand in DEFAULT_ROBOCASA_PYTHON_CANDIDATES:
            if cand.is_file():
                py_path = cand
                break
    if py_path is None or not py_path.is_file():
        raise FileNotFoundError(
            "No RoboCasa Python interpreter found. Set ETA_ROBOCASA_PYTHON or install under "
            f"{[str(p) for p in DEFAULT_ROBOCASA_PYTHON_CANDIDATES]}."
        )
    return py_path


def _parse_int_list_env(name: str) -> list[int] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


@dataclass
class _ProxyMjData:
    """Minimal MjData-compatible container exposing 7-DoF qpos/qvel to ControlV1Backend."""

    qpos: np.ndarray
    qvel: np.ndarray


class RoboCasaPandaEnv:
    """Drop-in ``RobosuitePandaEnv``/``LiberoPandaEnv``-compatible wrapper for RoboCasa365 tasks."""

    has_gripper: bool = True
    has_ft_sensor: bool = True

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
        layout_ids: list[int] | None = None,
        style_ids: list[int] | None = None,
        _rpc_client: Any = None,
        rpc_timeout_s: float | None = None,
    ) -> None:
        self.task_name = str(task_name)
        self.variant = variant or f"robocasa:{self.task_name}"
        self.seed = int(seed)
        self.render_offscreen = bool(render_offscreen)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.task_tier = classify_robocasa_task(self.task_name)
        self._rpc_timeout_s = DEFAULT_RPC_TIMEOUT_S if rpc_timeout_s is None else float(rpc_timeout_s)

        eff_layouts = layout_ids if layout_ids is not None else _parse_int_list_env("ETA_ROBOCASA_LAYOUT_IDS")
        eff_styles = style_ids if style_ids is not None else _parse_int_list_env("ETA_ROBOCASA_STYLE_IDS")

        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_drain: _StderrDrain | None = None
        self._rpc_override = _rpc_client
        if self._rpc_override is None:
            py_path = _resolve_robocasa_runtime()
            worker_script = Path(__file__).resolve().with_name("_robocasa_worker.py")
            env = dict(os.environ)
            # Keep the RoboCasa subprocess isolated from parent PYTHONPATH.
            env.pop("PYTHONPATH", None)
            env["MUJOCO_GL"] = (
                os.environ.get("ETA_ROBOCASA_MUJOCO_GL")
                or os.environ.get("ETA_CONTROL_CHILD_MUJOCO_GL")
                or os.environ.get("MUJOCO_GL")
                or "osmesa"
            )
            env["PYOPENGL_PLATFORM"] = env["MUJOCO_GL"]
            if env["MUJOCO_GL"].lower() == "osmesa":
                # Ubuntu 24.04 Mesa libOSMesa (libLLVM-20) collides with numba/llvmlite JIT (SIGSEGV rc=-11).
                env.setdefault("NUMBA_DISABLE_JIT", "1")
            if env["MUJOCO_GL"] == "egl" and not env.get("MUJOCO_EGL_DEVICE_ID"):
                raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
                vis = [t.strip() for t in raw_vis.split(",") if t.strip().isdigit()]
                if not vis:
                    n_nv = sum(p.name[6:].isdigit() for p in Path("/dev").glob("nvidia[0-9]*"))
                    vis = [str(i) for i in range(n_nv)]
                if vis:
                    env["MUJOCO_EGL_DEVICE_ID"] = vis[next(_EGL_DEVICE_RR) % len(vis)]
            env["CUDA_VISIBLE_DEVICES"] = ""
            env.setdefault("LP_NUM_THREADS", "1")
            env.setdefault("OMP_NUM_THREADS", "1")
            env.setdefault("OPENBLAS_NUM_THREADS", "1")
            env.setdefault("MKL_NUM_THREADS", "1")
            env.setdefault("MALLOC_ARENA_MAX", "2")
            env["ETA_OWNER_PID"] = str(os.getpid())
            extra_ld = [str(d) for d in DEFAULT_EXTRA_LIB_DIRS if d.is_dir()]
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
            self._stderr_drain = _StderrDrain(self._proc.stderr) if self._proc.stderr is not None else None

        try:
            meta = self._rpc(
                {
                    "op": "init",
                    "task_name": self.task_name,
                    "seed": self.seed,
                    "render_offscreen": self.render_offscreen,
                    "image_width": self.image_width,
                    "image_height": self.image_height,
                    "camera_names": camera_names,
                    "layout_ids": eff_layouts,
                    "style_ids": eff_styles,
                }
            )
        except Exception:
            self.close()
            raise

        self.task_language: str = str(meta["task_language"])
        self._raw_task_language: str = _resolve_robocasa_raw_task_language(meta)
        self.stove_dial_layout: tuple[str, ...] = tuple(
            str(x) for x in (meta.get("stove_dial_layout") or ()) if str(x).strip()
        )
        raw_slide_dir = meta.get("slide_direction")
        self.slide_direction: str | None = (
            str(raw_slide_dir).strip().lower()
            if isinstance(raw_slide_dir, str) and raw_slide_dir.strip()
            else None
        )
        self.layout_id = meta.get("layout_id")
        self.style_id = meta.get("style_id")
        self.camera_names: tuple[str, ...] = tuple(meta["camera_names"])
        self.q_home: np.ndarray = np.asarray(meta["q_home"], dtype=np.float64)
        self._base_body: str = str(meta["base_body"])
        self._base_to_world: np.ndarray = np.asarray(meta["base_to_world"], dtype=np.float64)
        self._joint_names: list[str] = list(meta["joint_names"])
        self._joint_limits_rad: np.ndarray = np.asarray(meta["joint_limits_rad"], dtype=np.float64)
        self._torque_limits_nm: np.ndarray = np.asarray(
            meta.get("torque_limits_nm", PANDA_TORQUE_LIMITS), dtype=np.float64
        )
        self._fixture_update_stride: int = int(meta.get("fixture_update_state_stride_control_steps", 5))
        self._fixture_update_hz: float = float(
            meta.get("fixture_update_state_hz", round(CONTROL_HZ / float(self._fixture_update_stride), 4))
        )
        self._camera_cals: dict[str, dict[str, Any]] = dict(meta["cameras"])
        self._robot_only_xml: str = str(meta["robot_only_xml"])
        self._static_support_cuboids_world: list[dict[str, Any]] = list(
            meta.get("static_support_cuboids_world") or ()
        )
        self._task_checker_source: str = str(meta.get("task_checker_source") or "")
        self._lazy_model: Any = None
        self._lazy_ee_site_id: int | None = None

        self.joint_qpos_idx = np.arange(7, dtype=int)
        self.joint_qvel_idx = np.arange(7, dtype=int)
        self.data = _ProxyMjData(qpos=self.q_home.copy(), qvel=np.zeros(7, dtype=np.float64))

        self.scene = ManipulationSceneConfig(
            variant=self.variant,
            task_name=self.task_name,
            seed=self.seed,
            force_violation_n=150.0,
            force_guard_n=125.0,
            max_episode_time_s=180.0,
            task_family="robocasa_manipulation",
        )
        self.wiped_mask = np.zeros(0, dtype=bool)
        self.marker_region = np.zeros(0, dtype=np.int32)
        self._snap: dict[str, Any] = {}
        self._checker_error: str | None = None
        self._rpc_checker_error: str | None = None
        self._closed: bool = False
        self._update_from_snap(meta["snap"])

    def _rpc(self, req: dict[str, Any]) -> Any:
        try:
            if self._rpc_override is not None:
                return self._rpc_override(req)
            return _rpc_subprocess(
                self._proc,
                req,
                stderr_drain=self._stderr_drain,
                label="RoboCasa",
                timeout_s=(
                    max(self._rpc_timeout_s, 300.0)
                    if req.get("op") == "init" and self._rpc_timeout_s >= DEFAULT_RPC_TIMEOUT_S
                    else self._rpc_timeout_s
                ),
            )
        except BaseException as exc:
            _latch_rpc_failure(self, exc)
            raise

    @property
    def control_dt(self) -> float:
        return float(CONTROL_DT)

    @property
    def control_hz(self) -> float:
        return float(CONTROL_HZ)

    def _update_from_snap(self, snap: dict[str, Any]) -> None:
        self._snap = snap
        self.control_step = int(snap["control_step"])
        self.sim_time_s = float(snap["sim_time_s"])
        self.data.qpos = np.asarray(snap["q"], dtype=np.float64)
        self.data.qvel = np.asarray(snap["dq"], dtype=np.float64)
        self._gripper_target_width_m = float(snap["gripper_target_width_m"])

    model = SubprocessMujocoControlEnv.model

    @property
    def ee_site_id(self) -> int:
        """Lazily resolve EE site id on ``self.model`` only when explicitly requested."""
        if self._lazy_ee_site_id is None:
            import mujoco

            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
            if sid < 0:
                raise RuntimeError("RoboCasa robot-only MJCF missing site 'gripper0_right_grip_site'")
            self._lazy_ee_site_id = int(sid)
        return self._lazy_ee_site_id

    def close(self) -> None:
        self._closed = True
        if self._rpc_override is not None:
            try:
                self._rpc_override({"op": "close"})
            except Exception:
                pass
            return
        proc = getattr(self, "_proc", None)
        if proc is not None:
            if proc.poll() is None:
                try:
                    self._rpc({"op": "close"})
                except Exception:
                    pass
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=2.0)
            streams = (
                (proc.stdin, proc.stdout)
                if getattr(self, "_stderr_drain", None) is not None
                else (proc.stdin, proc.stdout, proc.stderr)
            )
            for stream in streams:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        q_init: np.ndarray,
        *,
        q_null: np.ndarray | None = None,
        k_null: float = 0.0,
        null_weights: np.ndarray | None = None,
        iters: int = 45,
    ) -> np.ndarray:
        """Solve damped-least-squares null-space IK inside the RoboCasa worker subprocess."""
        if self._rpc_override is not None:
            from .controllers import solve_nullspace_ik

            return solve_nullspace_ik(
                self.model,
                self.ee_site_id,
                target_pos,
                target_R,
                q_init,
                q_null=q_null,
                k_null=k_null,
                null_weights=null_weights,
                iters=iters,
            )
        res = self._rpc(
            {
                "op": "solve_ik",
                "target_pos": np.asarray(target_pos, dtype=np.float64).reshape(3).tolist(),
                "target_R": np.asarray(target_R, dtype=np.float64).reshape(3, 3).tolist(),
                "q_init": np.asarray(q_init, dtype=np.float64).reshape(-1).tolist(),
                "q_null": None if q_null is None else np.asarray(q_null, dtype=np.float64).reshape(-1).tolist(),
                "k_null": float(k_null),
                "null_weights": (
                    None
                    if null_weights is None
                    else np.asarray(null_weights, dtype=np.float64).reshape(-1).tolist()
                ),
                "iters": int(iters),
            }
        )
        ik_st = res.get("ik_status")
        self._last_ik_status = dict(ik_st) if isinstance(ik_st, dict) else None
        return np.asarray(res["q"], dtype=np.float64)

    def compute_fk(self, q: np.ndarray, *, arm: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate world-frame ``(pos[3], quat_wxyz[4])`` at joint config ``q``."""
        del arm
        if self._rpc_override is not None:
            import mujoco
            from scipy.spatial.transform import Rotation

            d_tmp = mujoco.MjData(self.model)
            q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
            d_tmp.qpos[: len(q_arr)] = q_arr
            mujoco.mj_kinematics(self.model, d_tmp)
            pos = d_tmp.site_xpos[self.ee_site_id].copy()
            R = d_tmp.site_xmat[self.ee_site_id].reshape(3, 3).copy()
            q_xyzw = Rotation.from_matrix(R).as_quat()
            quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
            return pos, quat
        res = self._rpc(
            {
                "op": "compute_fk",
                "q": np.asarray(q, dtype=np.float64).reshape(-1).tolist(),
            }
        )
        return (
            np.asarray(res["pos"], dtype=np.float64).reshape(3),
            np.asarray(res["quat_wxyz"], dtype=np.float64).reshape(4),
        )

    def task_description(self) -> str:
        desc = build_audited_robocasa_instruction(
            task_name=self.task_name,
            raw_language=self.task_language,
            stove_dial_layout=getattr(self, "stove_dial_layout", ()) or None,
            slide_direction=getattr(self, "slide_direction", None),
        )
        return (
            f"{desc} Keep upper-arm links collision-free from the counter/table. "
            f"{_contact_force_safety_note(self.scene.force_violation_n, self.scene.force_guard_n)}"
        )

    def raw_task_description(self) -> str:
        """Return the unmodified upstream RoboCasa ``ep_meta['lang']`` plus generic safety boilerplate."""
        raw = str(getattr(self, "_raw_task_language", "") or getattr(self, "task_language", "") or "").strip()
        desc = (raw.rstrip(".") + ".") if raw else f"Complete {self.task_name}."
        return (
            f"{desc} Keep upper-arm links collision-free from the counter/table. "
            f"{_contact_force_safety_note(self.scene.force_violation_n, self.scene.force_guard_n)}"
        )

    @property
    def checker_error(self) -> str | None:
        _check_worker_alive(self)
        snap = getattr(self, "_snap", None)
        snap_err = snap.get("checker_error") if isinstance(snap, dict) else None
        return getattr(self, "_rpc_checker_error", None) or getattr(self, "_checker_error", None) or snap_err

    def task_success(self) -> bool:
        _check_worker_alive(self)
        if self.checker_error:
            return False
        return bool(self._snap.get("task_success", False))

    set_gripper_width = SubprocessMujocoControlEnv.set_gripper_width
    gripper_width_m = SubprocessMujocoControlEnv.gripper_width_m
    ee_pose = SubprocessMujocoControlEnv.ee_pose
    ee_jacobian = SubprocessMujocoControlEnv.ee_jacobian
    mass_matrix = SubprocessMujocoControlEnv.mass_matrix
    gravity_coriolis = SubprocessMujocoControlEnv.gravity_coriolis

    measured_wrench_world = SubprocessMujocoControlEnv.measured_wrench_world
    raw_wrench_world = SubprocessMujocoControlEnv.raw_wrench_world
    step_torque = SubprocessMujocoControlEnv.step_torque
    torque_limits_nm = SubprocessMujocoControlEnv.torque_limits_nm

    read_state = SubprocessMujocoControlEnv.read_state

    base_to_world = SubprocessMujocoControlEnv.base_to_world
    camera_calibration = SubprocessMujocoControlEnv.camera_calibration
    render_cameras = SubprocessMujocoControlEnv.render_cameras
    unproject_pixel = SubprocessMujocoControlEnv.unproject_pixel

    def export_robot_workspace(self, workspace_dir: Path) -> dict[str, str]:
        """Export robot-only Panda + PandaGripper MJCF and static spec (ZERO scene leaks)."""
        from ._mujoco_support import export_mujoco_panda_workspace
        from .controllers import panda_gripper_spec

        stride = int(getattr(self, "_fixture_update_stride", 5))
        update_hz = float(getattr(self, "_fixture_update_hz", round(CONTROL_HZ / float(stride), 4)))
        home_ee_quat = self.ee_pose()[2] if getattr(self, "_snap", None) else None
        return export_mujoco_panda_workspace(
            self,
            workspace_dir,
            mjcf_filename="panda_gripper.xml",
            robot="PandaOmron (stationary base + 7-DoF Panda + PandaGripper)",
            ee_site="gripper0_right_grip_site",
            ft_site="gripper0_right_ft_frame",
            has_ft_sensor=True,
            extra_spec={
                "fixture_update_state_hz": update_hz,
                "fixture_update_state_stride_control_steps": stride,
                "task_reachability_tier": self.task_tier,
                **panda_gripper_spec(
                    home_ee_quat,
                    [0.0, 0.0, 0.097, *PANDA_HAND_TO_GRIP_SITE_TRANSFORM[3:]],
                    width_range_m=(GRIPPER_MIN_WIDTH_M, GRIPPER_MAX_WIDTH_M),
                    base_to_world=self._base_to_world,
                    include_ref_quat=True,
                ),
            },
        )
