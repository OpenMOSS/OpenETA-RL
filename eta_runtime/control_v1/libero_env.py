"""Stage 1 LIBERO & LIBERO-Pro/Pro2 Panda adapter for control_v1.

Bridges all 130 official LIBERO tasks (``libero_spatial``, ``libero_object``,
``libero_goal``, ``libero_10``, ``libero_90``) and LIBERO-Pro / LIBERO-Pro2 OOD
evaluation suites behind the exact same 100 Hz direct-torque + wrist F/T +
calibrated RGB-D ``observe(point_queries=...)`` + robot-only workspace interface
as ``RobosuitePandaEnv``.

Architecture:
* Spawns ``_libero_worker.py`` in the LIBERO Python interpreter (``robosuite 1.4.x``),
  keeping the parent RL / MCP runtime cleanly on ``robosuite 1.5.2`` + ``mujoco 3.3.2``.
* Caches the 7-DoF MuJoCo kinematics/dynamics snapshot after every 100 Hz step and
  loads the exported robot-only MJCF locally for null-space IK (``ik_pd``), so
  ``osc``, ``ik_pd``, ``joint_pd``, and ``custom_torque`` all run with zero changes
  to ``ControlV1Backend`` or ``ActiveController``.
* Applies audited, ambiguity-free BDDL-grounded task clarifications and public
  manipulation guidance (zero scene coordinates or simulator state ever leaked).
"""

from __future__ import annotations

import collections
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._subprocess_env import DEFAULT_RPC_TIMEOUT_S, _StderrDrain, _close_mujoco_worker, _rpc_subprocess
from ._subprocess_env import (
    SubprocessMujocoControlEnv,
    _check_worker_alive,
    _contact_force_safety_note,
    _latch_rpc_failure,
    unproject_calibrated_pixel,
)
from .robosuite_env import (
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

# Optional default paths; override via ETA_LIBERO_PYTHON / ETA_LIBERO_CONFIG_PATH.
DEFAULT_LIBERO_PYTHON_CANDIDATES: tuple[Path, ...] = (
)
DEFAULT_LIBERO_PRO2_PYTHON_CANDIDATES: tuple[Path, ...] = (
)
DEFAULT_LIBERO_CONFIG_CANDIDATES: tuple[Path, ...] = (
)
DEFAULT_LIBERO_PRO2_CONFIG_CANDIDATES: tuple[Path, ...] = (
)
DEFAULT_EXTRA_LIB_DIRS: tuple[Path, ...] = (
)

# Audited BDDL goal clarifications for known LIBERO prompt omissions/ambiguities.
# Derived strictly from public BDDL goal semantics; zero scene coordinates leaked.
LIBERO_AUDITED_CLARIFICATIONS: dict[tuple[str, int], str] = {
    (
        "libero_10",
        8,
    ): "Place both moka pots on the flat stove cooking burner and ensure the flat stove is switched ON.",
    (
        "libero_goal",
        5,
    ): (
        "Push the plate onto the fixed, unmarked 8 x 8 cm table region beyond the flat stove burner, "
        "away from the knob (+X side of the stove on the main table, aligned with the stove in Y "
        "— not beside the stove in -Y)."
    ),
    (
        "libero_10",
        9,
    ): "Place the yellow-and-white mug inside the microwave heating chamber, and close the microwave door.",
    (
        "libero_10",
        3,
    ): (
        "Open the bottom drawer of the white cabinet if needed, place the black bowl inside the "
        "bottom drawer, and close the bottom drawer. "
        "Note: 'the black bowl' refers to the round gray-speckled bowl, NOT the tall pitch-black wine bottle."
    ),
    (
        "libero_goal",
        3,
    ): (
        "Open the top drawer of the dark 3-drawer wooden cabinet to place the black bowl inside the "
        "top drawer. Note: 'the black bowl' refers to the round gray-speckled bowl, NOT the tall "
        "pitch-black wine bottle."
    ),
    (
        "libero_90",
        1,
    ): "Close the top drawer of the wooden cabinet and place the black bowl on the flat exterior top surface of the cabinet.",
    (
        "libero_90",
        17,
    ): "Pick up the middle black bowl and stack it on top of the black bowl at the BACK (not the front bowl).",
    (
        "libero_90",
        33,
    ): "Close the microwave door fully shut (within 0.005 rad / ~0.29 deg of closed).",
    (
        "libero_90",
        38,
    ): "Place the right moka pot on the flat stove cooking burner and ensure the flat stove is switched ON.",
    (
        "libero_90",
        63,
    ): "Stack the left black bowl on the right black bowl so they touch, with the supporting bowl in the wooden tray.",
    (
        "libero_90",
        64,
    ): "Stack the right black bowl on the left black bowl so they touch, with the supporting bowl in the wooden tray.",
    (
        "libero_90",
        84,
    ): "Pick up the red mug and place it on the study table to the RIGHT OF the wooden desk caddy (outside the caddy, not inside its right compartment).",
    (
        "libero_90",
        85,
    ): "Pick up the solid-white porcelain mug and place it on the study table to the RIGHT OF the wooden desk caddy (outside the caddy, not inside its right compartment).",
}

LIBERO_AUDITED_VISUAL_NOTES: dict[tuple[str, int], str] = {
    (
        "libero_spatial",
        3,
    ): "Note: 'the cookie box' is the flat low-profile red-and-white 'COOKIES' box lying on the table directly beneath the target black bowl (not a tall upright carton or the dark wooden cabinet).",
    (
        "libero_spatial",
        4,
    ): "Note: 'the black bowl in the top drawer' starts inside the pulled-out open top drawer compartment in front of the wooden cabinet (not the distractor bowl sitting on the cabinet's flat top roof).",
    (
        "libero_spatial",
        5,
    ): "Note: the target black bowl starts perched on top of the small white ramekin (not the other black bowl perched on top of the flat red-and-white 'COOKIES' box).",
    (
        "libero_spatial",
        7,
    ): "Note: 'the black bowl on the stove' is the raised 3D gray-speckled bowl sitting on the burner (do not confuse it with the flat dark circular burner coil).",
    (
        "libero_spatial",
        9,
    ): "Note: 'the black bowl on the wooden cabinet' sits on the elevated dark-brown cabinet top surface (low dark-on-dark contrast in overview views).",
    (
        "libero_10",
        4,
    ): "Note: 'the white mug' refers to the solid-white porcelain mug (not the white-and-yellow patterned mug).",
    (
        "libero_10",
        6,
    ): "Note: 'the white mug' refers to the solid-white porcelain mug.",
    ("libero_90", 24): "Note: 'the black bowl' refers to the round gray-speckled bowl, NOT the tall pitch-black wine bottle.",
    ("libero_90", 25): "Note: 'the black bowl' refers to the round gray-speckled bowl, NOT the tall pitch-black wine bottle.",
    ("libero_90", 86): "Note: the middle book is the black book between the two yellow books.",
}

_CONFUSABLE_OBJECT_VISUAL_CUES: dict[str, str] = {
    "ketchup": "tall bright orange-red bottle with a silver/white cap ('TOMATO KETCHUP')—not the red-and-white gable-top 'Milk' carton",
    "bbq_sauce": "dark-brown bottle with a bright-orange cap ('BBQ SAUCE')",
    "salad_dressing": "cream-labeled bottle with a green/olive cap & neck",
    "alphabet_soup": "blue-and-orange cylindrical can ('ALPHABET SOUP' on a blue upper band with orange alphabet-letter base, gray lid)—not the gable-top 'Milk' carton",
    "tomato_sauce": "red cylindrical can with a green/white 'TOMATO SAUCE' label—not a flat rectangular butter/pudding carton or bottle",
    "cream_cheese": "flat white-and-blue rectangular carton ('Cream Cheese', not the red butter box)",
    "butter": "small flat red-and-yellow rectangular stick carton ('FARM FRESH BUTTER', not the larger yellow/orange 'SOFT BAKE' box)",
    "chocolate_pudding": "flat dark-brown/maroon rectangular box ('CHOCOLATE PUDDING' carton, not a bottle/jar)",
    "milk": "red-and-white gable-top carton—not a cylindrical can or narrow-neck bottle ('DAIRY FRESH Milk' with a cow illustration at the base)",
    "orange_juice": "yellow-and-white gable-top carton ('PURE ORANGE JUICE' with an orange-slice illustration)",
}
_CONFUSABLE_OBJECT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("ketchup", "bbq_sauce", "salad_dressing"),
    ("alphabet_soup", "tomato_sauce"),
    ("cream_cheese", "butter", "chocolate_pudding"),
    ("milk", "orange_juice"),
)


def _strip_bddl_comments(bddl_text: str) -> str:
    """Strip BDDL ``;`` line comments before section parsing."""
    return "\n".join(line.split(";", 1)[0] for line in bddl_text.splitlines())


def _extract_bddl_section(bddl_text: str, section_header: str) -> str:
    """Extract a balanced S-expression block starting with ``section_header``, or ``''``."""
    lower = _strip_bddl_comments(bddl_text).lower()
    match = re.search(re.escape(section_header.lower()) + r"(?=[\s()])", lower)
    if match is None:
        return ""
    start = match.start()
    depth = 0
    for idx in range(start, len(lower)):
        ch = lower[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return lower[start : idx + 1]
    return lower[start:]


def _extract_bddl_goal_block(bddl_text: str) -> str:
    """Extract the balanced ``(:goal ...)`` S-expression from a BDDL string, or ``''`` if absent."""
    return _extract_bddl_section(bddl_text, "(:goal")


_STANDARD_LIBERO_SUITES: frozenset[str] = frozenset({
    "libero_90",
    "libero_10",
    "libero_goal",
    "libero_object",
    "libero_spatial",
})


def _extract_bddl_language(bddl_text: str) -> str:
    """Extract the case-preserved ``(:language ...)`` text from a BDDL string, or ``''``."""
    stripped = _strip_bddl_comments(bddl_text)
    match = re.search(r"\(\s*:language(?=[\s()])", stripped, re.IGNORECASE)
    if match is None:
        return ""
    start = match.start()
    depth = 0
    for idx in range(start, len(stripped)):
        ch = stripped[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return " ".join(stripped[match.end() : idx].split())
    return " ".join(stripped[match.end() :].split())


def _base_libero_suite(suite_name: str) -> str:
    """Strip optional LIBERO-Pro2.0 case suffix (e.g. ``libero_spatial__S14`` -> ``libero_spatial``)."""
    return str(suite_name or "").split("__", 1)[0].strip()


def _resolve_libero_task_language(*, suite_name: str, raw_language: str, bddl_text: str) -> str:
    """Prefer BDDL ``(:language ...)`` on perturbed/custom suites where ``task.language`` stays stale."""
    base_suite = _base_libero_suite(suite_name)
    if bddl_text and base_suite not in _STANDARD_LIBERO_SUITES:
        bddl_lang = _extract_bddl_language(bddl_text)
        if bddl_lang:
            return bddl_lang
    return str(raw_language)


def _extract_bddl_goal_predicates(goal_block: str) -> list[str]:
    """Return all atomic BDDL predicate names (lowercase) inside a ``(:goal ...)`` block."""
    if not goal_block:
        return []
    skip = {":goal", "and", "or", "not", "forall", "exists"}
    preds: list[str] = []
    for m in re.finditer(r"\(\s*([a-z0-9_:-]+)\b", goal_block):
        tok = m.group(1)
        if tok not in skip:
            preds.append(tok)
    return preds


def _parse_bddl_objects(bddl_text: str) -> dict[str, list[str]]:
    """Parse ``(:objects ...)`` into ``{bddl_type: [instance_name, ...]}``."""
    obj_block = _extract_bddl_section(bddl_text, "(:objects")
    if not obj_block:
        return {}
    inner = re.sub(r"^\(\s*:objects\b", "", obj_block).rstrip(") \t\r\n")
    type_map: dict[str, list[str]] = {}
    for m in re.finditer(
        r"([a-z0-9][a-z0-9_-]*(?:\s+[a-z0-9][a-z0-9_-]*)*)\s+-\s+([a-z0-9][a-z0-9_-]*)",
        inner,
    ):
        insts = [tok for tok in m.group(1).strip().split() if tok]
        obj_type = m.group(2).strip()
        if insts and obj_type:
            type_map.setdefault(obj_type, []).extend(insts)
    return type_map


def _parse_bddl_init_locations(bddl_text: str) -> dict[str, tuple[str, str]]:
    """Parse ``(:init ...)`` ``(On x loc)`` / ``(In x loc)`` into ``{entity: (prep, loc)}``."""
    init_block = _extract_bddl_section(bddl_text, "(:init")
    if not init_block:
        return {}
    locs: dict[str, tuple[str, str]] = {}
    for m in re.finditer(r"\(\s*(on|in)\s+([a-z0-9][a-z0-9_-]*)\s+([a-z0-9][a-z0-9_-]*)\s*\)", init_block):
        prep, ent, loc = m.group(1), m.group(2), m.group(3)
        locs[ent] = (prep, loc)
    return locs


def _parse_bddl_goal_atoms(goal_block: str) -> list[tuple[str, ...]]:
    """Parse atomic predicate tuples inside ``(:goal ...)``."""
    if not goal_block:
        return []
    skip = {":goal", "and", "or", "not", "forall", "exists"}
    atoms: list[tuple[str, ...]] = []
    for m in re.finditer(r"\(\s*([a-z0-9_:-]+)((?:\s+[a-z0-9_:-]+)+)\s*\)", goal_block):
        pred = m.group(1)
        if pred in skip:
            continue
        args = tuple(m.group(2).strip().split())
        atoms.append((pred, *args))
    return atoms


def _humanize_bddl_entity(name: str) -> str:
    """Convert a BDDL entity name like ``akita_black_bowl_2`` into a clean label."""
    base = re.sub(r"_\d+$", "", name.lower())
    overrides = {
        "akita_black_bowl": "black bowl",
        "white_bowl": "white bowl",
        "porcelain_mug": "solid-white porcelain mug",
        "white_yellow_mug": "yellow-and-white patterned mug",
        "red_coffee_mug": "red mug",
        "butter": "butter",
        "moka_pot": "moka pot",
        "plate": "plate",
        "yellow_book": "yellow book",
        "black_book": "black book",
        "glazed_rim_porcelain_ramekin": "ramekin",
        "cookies": "cookies box",
        "wooden_cabinet": "wooden cabinet",
        "white_cabinet": "white cabinet",
        "wooden_two_layer_shelf": "two-layer shelf",
        "wooden_tray": "wooden tray",
        "flat_stove": "flat stove",
        "desk_caddy": "desk caddy",
        "microwave": "microwave",
    }
    return overrides.get(base, base.replace("_", " "))


def _format_multi_cat_labels(insts: list[str]) -> str:
    """Format category instance labels, adding counts only when any label repeats."""
    counts = collections.Counter(_humanize_bddl_entity(x) for x in insts)
    if not counts:
        return ""
    if max(counts.values()) == 1:
        return ", ".join(sorted(counts))
    return ", ".join(
        f"{cnt} {lbl}{'s' if cnt >= 2 else ''}" for lbl, cnt in sorted(counts.items())
    )


def _humanize_bddl_location(prep: str, loc: str) -> str:
    """Convert a BDDL ``:init`` region/support token into a coordinate-free spatial cue."""
    low = loc.lower()
    if low == "cookies_1":
        return "on top of the cookies box"
    if "ramekin" in low and "between_plate_ramekin" not in low and "next_to_ramekin" not in low:
        return "on top of the ramekin"
    if low.endswith("_top_side"):
        host = _humanize_bddl_entity(low[: -len("_top_side")])
        return f"on top of the {host}"
    if low.endswith("_top_region"):
        host = _humanize_bddl_entity(low[: -len("_top_region")])
        slot = "drawer" if "cabinet" in host else "shelf"
        return f"inside the top {slot} of the {host}"
    if low.endswith("_bottom_region"):
        host = _humanize_bddl_entity(low[: -len("_bottom_region")])
        slot = "drawer" if "cabinet" in host else "shelf"
        return f"inside the bottom {slot} of the {host}"
    if low.endswith("_cook_region"):
        return "on the flat stove burner"

    surface = ""
    for prefix, surf_label in (
        ("kitchen_table_", "on the kitchen table"),
        ("living_room_table_", "on the living room table"),
        ("study_table_", "on the study table"),
        ("main_table_", "on the table"),
    ):
        if low.startswith(prefix):
            surface = surf_label
            break

    if "between_plate_ramekin" in low:
        cue = "between the plate and the ramekin"
    elif "next_to_ramekin" in low:
        cue = "next to the ramekin"
    elif "next_to_plate" in low:
        cue = "next to the plate"
    elif "next_to_box" in low:
        cue = "next to the cookies box"
    elif "table_center" in low:
        cue = "at the table center"
    elif "desk_caddy_front_left" in low:
        cue = "in front of the middle of the desk caddy"
    elif "_front_init_region" in low or "_front_region" in low:
        cue = "at the front"
    elif "_back_init_region" in low or "_back_region" in low:
        cue = "at the back"
    elif "_middle_init_region" in low or "_middle_region" in low:
        cue = "in the middle"
    elif "_left_init_region" in low or "_left_region" in low:
        cue = "on the left"
    elif "_right_init_region" in low or "_right_region" in low:
        cue = "on the right"
    else:
        return ""

    if surface and surface not in cue:
        return f"{cue} ({surface})"
    return cue


def _build_bddl_disambiguation_notes(
    *,
    suite_name: str,
    task_id: int,
    bddl_text: str,
    goal_block: str,
    stove_front_goal: bool,
) -> list[str]:
    """Derive automated multi-instance & ``:init`` spatial-anchor cues from BDDL without coord leaks."""
    suite_name = _base_libero_suite(suite_name)
    notes: list[str] = []
    if not bddl_text.strip():
        if suite_name == "libero_spatial":
            notes.append("Note: multiple visually similar black bowls are present.")
        return notes

    type_map = _parse_bddl_objects(bddl_text)
    init_locs = _parse_bddl_init_locations(bddl_text)
    goal_atoms = _parse_bddl_goal_atoms(goal_block)

    all_insts = [inst for insts in type_map.values() for inst in insts]
    cat_groups: dict[str, list[str]] = {}
    for inst in all_insts:
        for cat in ("bowl", "mug", "book", "plate", "butter", "moka_pot"):
            if cat in inst:
                cat_groups.setdefault(cat, []).append(inst)

    multi_types = {t: insts for t, insts in type_map.items() if len(insts) >= 2}
    multi_cats = {c: insts for c, insts in cat_groups.items() if len(insts) >= 2}
    multi_entities = {
        inst
        for insts in list(multi_types.values()) + list(multi_cats.values())
        for inst in insts
    }

    goal_entities: list[str] = []
    for atom in goal_atoms:
        for arg in atom[1:]:
            if arg in all_insts and arg not in goal_entities:
                goal_entities.append(arg)
    goal_text_low = goal_block.lower()
    moved_targets: set[str] = set()
    acted_targets: set[str] = set()
    receivers: set[str] = set()
    for atom in goal_atoms:
        pred = atom[0].lower()
        args = atom[1:]
        if pred in ("on", "in") and len(args) >= 2:
            if args[0] in all_insts:
                moved_targets.add(args[0])
            if args[1] in all_insts:
                receivers.add(args[1])
        elif len(args) >= 1 and args[0] in all_insts:
            acted_targets.add(args[0])
    all_moved = moved_targets | acted_targets

    goal_cats = {
        cat
        for cat in multi_cats
        if any(cat in ge for ge in goal_entities) or cat in goal_text_low
    }
    goal_types = {
        t
        for t, insts in multi_types.items()
        if any(inst in goal_entities for inst in insts)
    }

    # 1. Multi-instance & visually-similar-object warnings, scoped to goal-referenced classes.
    if suite_name == "libero_spatial" or (
        len(type_map.get("akita_black_bowl", ())) >= 2 and "akita_black_bowl" in goal_types
    ):
        bowl_moved = sum(1 for inst in type_map.get("akita_black_bowl", ()) if inst in all_moved)
        notes.append(
            "Note: multiple black bowls are involved in the goal."
            if bowl_moved >= 2
            else "Note: multiple visually similar black bowls are present."
        )
    elif len(multi_cats.get("bowl", ())) >= 2 and "bowl" in goal_cats:
        bowl_moved = sum(1 for inst in multi_cats["bowl"] if inst in all_moved)
        notes.append(
            "Note: multiple bowls are involved in the goal."
            if bowl_moved >= 2
            else "Note: multiple bowls are present."
        )

    if len(multi_cats.get("mug", ())) >= 2 and "mug" in goal_cats:
        mugs = multi_cats["mug"]
        moved_mugs = [inst for inst in mugs if inst in moved_targets]
        if len(moved_mugs) >= 2:
            notes.append(
                f"Note: multiple mugs are involved in the goal ({_format_multi_cat_labels(moved_mugs)})."
            )
        else:
            notes.append(f"Note: multiple mugs are present ({_format_multi_cat_labels(mugs)}).")

    if len(multi_cats.get("book", ())) >= 2 and "book" in goal_cats:
        book_summary = _format_multi_cat_labels(multi_cats["book"])
        yellow_cue = (
            "; 'yellow book' covers render pale cream / dull gray-tan rather than bright yellow"
            if any("yellow_book" in b for b in multi_cats["book"])
            else ""
        )
        book_moved = sum(1 for inst in multi_cats["book"] if inst in all_moved)
        notes.append(
            f"Note: multiple books are involved in the goal ({book_summary}{yellow_cue})."
            if book_moved >= 2
            else f"Note: multiple books are present ({book_summary}{yellow_cue})."
        )

    for dup_type, dup_label in (
        ("butter", "butter boxes"),
        ("moka_pot", "moka pots"),
        ("plate", "plates"),
    ):
        if len(multi_types.get(dup_type, ())) >= 2 and dup_type in goal_types:
            dup_moved = sum(1 for inst in multi_types[dup_type] if inst in all_moved)
            notes.append(
                f"Note: multiple {dup_label} are involved in the goal."
                if dup_moved >= 2
                else f"Note: multiple visually similar {dup_label} are present."
            )

    # 2. Automated BDDL :init spatial-anchor cues for goal-referenced objects in multi-instance/non-trivial spots.
    anchor_clauses: list[str] = []
    for ent in goal_entities:
        if ent not in init_locs:
            continue
        prep, loc = init_locs[ent]
        loc_cue = _humanize_bddl_location(prep, loc)
        if not loc_cue:
            continue
        is_multi = ent in multi_entities
        is_non_table_start = any(
            tok in loc for tok in ("cabinet", "microwave", "stove", "cookies", "ramekin", "caddy")
        )
        if not (is_multi or is_non_table_start):
            continue
        if ent in all_moved and ent in receivers:
            role = "target object/support"
        elif ent in all_moved:
            role = "target object"
        elif ent in receivers:
            role = "target support/receiver"
        else:
            role = "target object"
        anchor_clauses.append(f"{role} ({_humanize_bddl_entity(ent)}) starts {loc_cue}")

    if anchor_clauses:
        notes.append("Initial scene anchor: " + "; ".join(anchor_clauses) + ".")

    # 3. Visual distinction for solid-white vs yellow-and-white mugs when both are in the scene.
    if (suite_name, int(task_id)) not in LIBERO_AUDITED_VISUAL_NOTES:
        if len(multi_cats.get("mug", ())) >= 2 and "mug" in goal_cats:
            has_wy = any("white_yellow_mug" in m for m in multi_cats["mug"])
            has_pm = any("porcelain_mug" in m for m in multi_cats["mug"])
            if has_wy and has_pm:
                if any("porcelain_mug" in e for e in goal_entities):
                    notes.append(
                        "Note: 'the white mug' refers to the solid-white porcelain mug "
                        "(not the yellow-and-white patterned mug)."
                    )
                if any("white_yellow_mug" in e for e in goal_entities):
                    notes.append(
                        "Note: 'the yellow and white mug' refers to the yellow-and-white patterned mug "
                        "(not the solid-white porcelain mug)."
                    )

    # 4. Desk caddy compartment vs exterior tabletop region & relative tabletop zone disambiguation.
    cleaned_low = _strip_bddl_comments(bddl_text).lower()
    if "study_table_desk_caddy_right_region" in goal_block:
        notes.append(
            "Target placement is an unmarked ~10x10 cm zone on the study table opposite the "
            "midpoint of the desk caddy's initial right side, centered ~6-8 cm beyond its initial outside right edge "
            "(object seated on the table within that fixed zone)."
        )
    elif "desk_caddy_1" in cleaned_low:
        for region_tok, region_note in (
            ("desk_caddy_1_front_contain_region",
             "Target placement is INSIDE the low center-front pocket of the wooden desk caddy "
             "(between the short front rail and center divider, NOT the left/right side compartments), "
             "seated on the caddy floor (not wedged or perched on the rail/dividers)."),
            (
                "desk_caddy_1_back_contain_region",
                "Target placement is INSIDE the center-rear slot/compartment of the wooden desk caddy "
                "(between the center divider and rear wall; NOT the front slot or left/right side compartments), "
                "seated on the caddy floor (not wedged or perched on the dividers/walls).",
            ),
            (
                "desk_caddy_1_left_contain_region",
                "Target placement is INSIDE the left compartment of the wooden desk caddy, "
                "seated on the caddy floor (not wedged or perched on the rail/dividers).",
            ),
            (
                "desk_caddy_1_right_contain_region",
                "Target placement is INSIDE the right compartment of the wooden desk caddy, "
                "seated on the caddy floor (not wedged or perched on the rail/dividers).",
            ),
        ):
            if region_tok in goal_block:
                notes.append(region_note)
                break

    if re.search(
        r"[a-z0-9_]+(?:_plate_left_region|_plate_right_region|_porcelain_mug_front_region)\b",
        goal_block,
    ):
        notes.append(
            "Target placement is an unmarked ~10x10 cm tabletop zone fixed immediately adjacent "
            "on the specified side of the reference object's starting position."
        )

    # 4b. Agentview front/back tabletop perspective note when goal entities or goal targets
    # reference *_front_init_region, *_back_init_region, or *_front_region (skip overrides that
    # already state +X/-X or agentview perspective, e.g. libero_goal:5, while covering libero_90:17).
    override_low = (LIBERO_AUDITED_CLARIFICATIONS.get((suite_name, int(task_id))) or "").lower()
    override_has_perspective = (
        "agentview" in override_low or "+x" in override_low or "-x" in override_low
    )
    if not override_has_perspective:
        def _references_region(pat: str) -> bool:
            return any(bool(re.search(pat, init_locs[ent][1])) for ent in goal_entities if ent in init_locs) or bool(
                re.search(r"[a-z0-9_]+" + pat, goal_block)
            )

        if stove_front_goal:
            notes.append(
                "The unmarked 8 x 8 cm table zone lies beyond the burner on the stove's +X side, "
                "aligned in Y and away from the knob."
            )
        elif _references_region(r"(?:_front_init_region|_back_init_region|_middle_init_region|_front_region|_front_contain_region|_back_contain_region)\b"):
            p_note = (
                "Perspective note: tabletop 'front' and 'back' follow the agentview camera "
                "perspective ('front' = foreground closer to agentview / farther from the robot "
                "base; 'back' = background farther from agentview / closer to the robot base)."
            )
            if any(ent in init_locs and init_locs[ent][1].endswith("_middle_init_region") for ent in goal_entities):
                p_note += " Here 'middle' is the front-to-back (top-to-bottom in agentview) middle object, not the left-to-right median."
            notes.append(p_note)
        if _references_region(r"(?:_left_init_region|_right_init_region|_left_region|_right_region|_left_contain_region|_right_contain_region)\b"):
            notes.append(
                "Perspective note: scene 'left' and 'right' follow the agentview camera "
                "perspective ('left' = image-left in agentview / toward the robot's right-hand "
                "side; 'right' = image-right in agentview / toward the robot's left-hand side, "
                "opposite the robot's own facing)."
            )

    # 5. BDDL-gated visual-identity cues for confusable libero_object clutter.
    def _bddl_base_key(inst: str) -> str:
        return re.sub(r"_\d+$", "", inst.lower()).replace("-", "_")

    inst_keys = [_bddl_base_key(inst) for inst in all_insts]
    moved_keys = [_bddl_base_key(inst) for inst in all_moved]
    emitted_target_keys: set[str] = set()
    for group in _CONFUSABLE_OBJECT_GROUPS:
        present_keys = [k for k in group if k in inst_keys]
        if len(present_keys) < 2:
            continue
        target_keys = [k for k in group if k in moved_keys]
        if not target_keys:
            continue
        emitted_target_keys.update(target_keys)
        if len(target_keys) == 1:
            tk = target_keys[0]
            others = ", ".join(k.replace("_", " ") for k in present_keys if k != tk)
            notes.append(
                f"Visual identity: '{tk.replace('_', ' ')}' is the "
                f"{_CONFUSABLE_OBJECT_VISUAL_CUES[tk]} (distinct from {others})."
            )
        else:
            parts = [
                f"'{k.replace('_', ' ')}' = {_CONFUSABLE_OBJECT_VISUAL_CUES[k]}"
                for k in present_keys
            ]
            notes.append(
                f"Visual identity ({', '.join(k.replace('_', ' ') for k in target_keys)}): "
                + "; ".join(parts)
                + "."
            )

    if suite_name == "libero_object":
        has_distractor = any(
            not any(
                arg == inst or arg.startswith(f"{inst}_")
                for atom in goal_atoms
                for arg in atom[1:]
            )
            for inst in all_insts
        )
        if has_distractor:
            for tk in dict.fromkeys(moved_keys):
                if tk in _CONFUSABLE_OBJECT_VISUAL_CUES and tk not in emitted_target_keys:
                    notes.append(
                        f"Visual identity: '{tk.replace('_', ' ')}' is the "
                        f"{_CONFUSABLE_OBJECT_VISUAL_CUES[tk]}."
                    )
                    emitted_target_keys.add(tk)

    return notes


def build_audited_libero_instruction(
    *,
    suite_name: str,
    task_id: int,
    raw_language: str,
    bddl_text: str = "",
    task_name: str = "",
) -> str:
    """Build an audited, ambiguity-free public instruction from LIBERO language + goal ops.

    Gates notes strictly on parsed BDDL ``:objects`` / ``:init`` / ``:goal`` predicates
    (never surface nouns) and verified BDDL-goal clarifications—never scene coordinates.
    """
    base_suite = _base_libero_suite(suite_name)
    override = LIBERO_AUDITED_CLARIFICATIONS.get((base_suite, int(task_id)))
    eff_language = _resolve_libero_task_language(
        suite_name=base_suite, raw_language=raw_language, bddl_text=bddl_text
    )
    base = override if override is not None else eff_language.strip().rstrip(".") + "."
    goal_block = _extract_bddl_goal_block(bddl_text)
    pos_goal_block = re.sub(r"\(\s*not\s*\([^()]*\)\s*\)", " ", goal_block)
    goal_preds = _extract_bddl_goal_predicates(pos_goal_block)
    goal_atoms = _parse_bddl_goal_atoms(pos_goal_block)
    obj_insts = {inst for insts in _parse_bddl_objects(bddl_text).values() for inst in insts}
    ontop_receivers = list(
        dict.fromkeys(
            _humanize_bddl_entity(atom[2])
            for atom in goal_atoms
            if len(atom) >= 3
            and atom[0] == "on"
            and atom[1] in obj_insts
            and atom[2] in obj_insts
        )
    )

    notes: list[str] = []
    if goal_block:
        has_turnoff = "turnoff" in goal_preds
        has_turnon = "turnon" in goal_preds
    else:
        words = base.lower()
        has_turnoff = bool(re.search(r"\b(turn\s+off|switches\s+off)\b", words))
        has_turnon = bool(re.search(r"\b(turn\s+on|switches\s+on)\b", words))

    if ontop_receivers:
        rec_desc = (
            f"the {ontop_receivers[0]}"
            if len(ontop_receivers) == 1
            else f"a receiver object ({', '.join(ontop_receivers)})"
        )
        notes.append(
            f"Note: placement on {rec_desc} requires physical support on {rec_desc} (off the table) "
            f"with the object's center seated within the interior of {rec_desc}."
        )

    if any(a[0] == "open" and len(a) >= 2 and "cabinet" in a[1] for a in goal_atoms):
        notes.append(
            "Cabinet drawer Open requires pulling the drawer >14 cm along its slide axis. "
            "Pull near the full 16 cm mechanical stop (viscous slide damping can resist pulling before the stop) "
            "and verify travel by comparing the same feature before and after—panel-to-panel or handle-to-handle—"
            "rather than mixing the protruding handle with the closed cabinet face."
        )
    if any(a[0] == "close" and len(a) >= 2 and "cabinet" in a[1] for a in goal_atoms):
        if task_name.lower().startswith("kitchen_scene10_"):
            notes.append(
                "Cabinet drawer Close requires pushing the drawer past flush "
                "(-Y in world frame, pushing the protruding front face inward rather than the fixed +X side panel)."
            )
        else:
            notes.append("Cabinet drawer Close requires pushing the drawer past flush.")
    if any(a[0] == "open" and len(a) >= 2 and "microwave" in a[1] for a in goal_atoms):
        notes.append(
            "At submission, the door panel must be rotated more than 1.3 rad from its closed "
            "position about its +X-side hinge. Note: the handle bar protrudes ~5.4 cm forward "
            "from the door panel (~0.22 rad initial angle offset), so measuring rotation from the "
            "handle overestimates panel rotation; the hinge opens to ~2.09 rad, so swing the door "
            "well past 1.6 rad rather than stopping near 1.3–1.4 rad."
        )
    wine_rack_objs = list(
        dict.fromkeys(
            a[1] for a in goal_atoms if len(a) >= 3 and "wine_rack" in a[2] and "top_region" in a[2]
        )
    )
    if wine_rack_objs:
        obj_label = (
            "wine bottle"
            if len(wine_rack_objs) == 1 and "wine_bottle" in wine_rack_objs[0]
            else (
                _humanize_bddl_entity(wine_rack_objs[0])
                if len(wine_rack_objs) == 1
                else "target object"
            )
        )
        notes.append(
            f"Target placement requires the {obj_label} to rest supported on the upper-tier cradle of the wine rack "
            "(off the table, within ±10 cm of lateral center)."
        )
    stove_objs = list(
        dict.fromkeys(
            a[1]
            for a in goal_atoms
            if a[0] == "on" and len(a) >= 3 and re.fullmatch(r"flat_stove_\d+_cook_region", a[2])
        )
    )
    if stove_objs:
        cookware_toks = ("moka_pot", "frypan", "pot", "pan", "skillet", "kettle")
        stove_label = (
            "cookware"
            if all(any(tok in o for tok in cookware_toks) for o in stove_objs)
            else (
                _humanize_bddl_entity(stove_objs[0])
                if len(stove_objs) == 1
                else "target object"
            )
        )
        notes.append(f"At submission, the {stove_label} must rest supported on the stove over the burner region.")
    if any(
        a[0] == "in" and len(a) >= 3 and "ketchup" in a[1] and "cabinet" in a[2] and "region" in a[2]
        for a in goal_atoms
    ):
        notes.append(
            "At submission, drawer containment passes if either the ketchup bottle's body center is inside "
            "the drawer region (< 5.6 cm above the drawer floor, e.g., lying inside the drawer) or the bottle "
            "rests upright and stably supported on the drawer floor with its base footprint inside the drawer cavity."
        )
    if any(
        a[0] == "in" and len(a) >= 3 and "bowl" in a[1] and "cabinet" in a[2] and "region" in a[2]
        for a in goal_atoms
    ):
        notes.append(
            "At submission, the bowl must rest flat on the drawer floor inside the drawer cavity "
            "(rim at or below the drawer side walls, not perched or tilted on the drawer rim)."
        )
    if any(
        a[0] == "in" and len(a) >= 3 and "frypan" in a[1] and "shelf" in a[2] and "region" in a[2]
        for a in goal_atoms
    ):
        notes.append(
            "At submission, the shelf bay is shallow front-to-back (~17 cm); the verifier accepts the "
            "frying pan either when its body origin lies inside the target interior shelf bay region "
            "or when its loaded support footprint rests stably inside that bay."
        )

    if has_turnoff:
        notes.append(
            "Flat stove OFF: rotate the rotary knob laterally clockwise viewed from above to < 0.0 rad "
            "(note: the red burner glow turns gray near 0.5 rad before reaching < 0.0 rad, so stopping "
            "when it first turns gray still fails OFF)."
        )
    elif has_turnon:
        notes.append(
            "Flat stove ON: if not already glowing bright red, rotate the rotary knob laterally counterclockwise viewed from above to >= 0.5 rad "
            "(burner turns bright red)."
        )

    shelf_receivers = {
        a[2] for a in goal_atoms if len(a) == 3 and a[0] in ("in", "on")
        and re.fullmatch(r"wooden_two_layer_shelf_\d+_(?:top_side|top_region|bottom_region)", a[2])
    }
    for region_tok, shelf_note in (
        ("top_side", "Target surface is the TOP EXTERIOR roof of the two-layer shelf/cabinet."),
        (
            "top_region",
            "Target placement is inside the UPPER INTERIOR shelf compartment (below the solid exterior roof, "
            "not on top of the roof).",
        ),
        (
            "bottom_region",
            "Target surface is the BOTTOM COMPARTMENT / tabletop bay UNDER the middle "
            "interior shelf board (not on top of the middle shelf board).",
        ),
    ):
        receivers = [r for r in shelf_receivers if r.endswith("_" + region_tok)]
        if not receivers:
            continue
        notes.append(shelf_note)
        if region_tok == "top_region" and len(receivers) == 1:
            shelf = receivers[0].removesuffix("_top_region")
            placement = _parse_bddl_init_locations(bddl_text).get(shelf, ("", ""))[1]
            regions = _extract_bddl_section(bddl_text, "(:regions") if placement.startswith("study_table_") else ""
            region = _extract_bddl_section(regions, "(" + placement.removeprefix("study_table_"))
            yaw = _extract_bddl_section(region, "(:yaw_rotation")
            if re.fullmatch(r"\(:target\s+study_table\s*\)", _extract_bddl_section(region, "(:target")) and (
                not yaw or re.fullmatch(r"\(:yaw_rotation\s*\(\s*\(\s*0(?:\.0+)?\s+0(?:\.0+)?\s*\)\s*\)\s*\)", yaw)
            ):
                notes.append("The upper compartment opens toward the center of the table (world -Y).")
        break

    notes.extend(
        _build_bddl_disambiguation_notes(
            suite_name=base_suite,
            task_id=task_id,
            bddl_text=bddl_text,
            goal_block=goal_block,
            stove_front_goal=any(
                len(a) == 3 and a[0] == "on" and a[2] == "main_table_stove_front_region" for a in goal_atoms
            ),
        )
    )
    visual_note = LIBERO_AUDITED_VISUAL_NOTES.get((base_suite, int(task_id)))
    if visual_note:
        notes.append(visual_note)

    suffix = (" " + " ".join(notes)) if notes else ""
    return f"[{suite_name}:{task_id}] {base}{suffix}"


def resolve_libero_variant(variant: str) -> tuple[str, str, int] | None:
    """Parse ``libero:<suite>:<task_id>`` or ``libero_pro2:<suite>:<task_id>``.

    Returns ``(backend_kind, suite_name, task_id)`` or ``None`` if not a LIBERO variant.
    """
    raw = variant.strip()
    for prefix in ("libero:", "libero_pro2:", "libero_pro:"):
        if raw.startswith(prefix):
            rest = raw[len(prefix) :].strip()
            parts = rest.split(":")
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid LIBERO variant {variant!r}; expected '{prefix}<suite>:<task_id>'"
                )
            suite_name = parts[0].strip()
            task_id = int(parts[1].strip())
            backend_kind = "libero_pro2" if prefix == "libero_pro2:" else "libero"
            return backend_kind, suite_name, task_id
    return None


def _safe_is_file(path: Path) -> bool:
    """Return True if *path* is a regular file, swallowing PermissionError/OSError on unreadable dirs."""
    try:
        return path.is_file()
    except OSError:
        return False


def _resolve_libero_runtime(backend_kind: str) -> tuple[Path, Path | None]:
    if backend_kind == "libero_pro2":
        py_env = os.environ.get("ETA_LIBERO_PRO2_PYTHON")
        cfg_env = os.environ.get("ETA_LIBERO_PRO2_CONFIG_PATH")
        py_cands = DEFAULT_LIBERO_PRO2_PYTHON_CANDIDATES
        cfg_cands = DEFAULT_LIBERO_PRO2_CONFIG_CANDIDATES
    else:
        py_env = os.environ.get("ETA_LIBERO_PYTHON")
        cfg_env = os.environ.get("ETA_LIBERO_CONFIG_PATH")
        py_cands = DEFAULT_LIBERO_PYTHON_CANDIDATES
        cfg_cands = DEFAULT_LIBERO_CONFIG_CANDIDATES

    py_path: Path | None = Path(py_env) if py_env else None
    if py_path is None:
        for cand in py_cands:
            if _safe_is_file(cand):
                py_path = cand
                break
    if py_path is None or not _safe_is_file(py_path):
        raise FileNotFoundError(
            f"No LIBERO Python interpreter found for {backend_kind!r}. "
            f"Set ETA_LIBERO_PYTHON or install under {[str(p) for p in py_cands]}."
        )

    cfg_path: Path | None = Path(cfg_env) if cfg_env else None
    if cfg_path is None:
        for cand in cfg_cands:
            if _safe_is_file(cand / "config.yaml"):
                cfg_path = cand
                break
    return py_path, cfg_path


@dataclass
class _ProxyMjData:
    """Minimal MjData-compatible container exposing 7-DoF qpos/qvel to ControlV1Backend."""

    qpos: np.ndarray
    qvel: np.ndarray


class LiberoPandaEnv:
    """Drop-in ``RobosuitePandaEnv``-compatible wrapper for LIBERO / LIBERO-Pro2 tasks."""

    has_gripper: bool = True
    has_ft_sensor: bool = True

    def __init__(
        self,
        *,
        backend_kind: str = "libero",
        suite_name: str,
        task_id: int,
        variant: str | None = None,
        seed: int = 0,
        render_offscreen: bool = True,
        camera_names: tuple[str, ...] | None = None,
        image_width: int = DEFAULT_IMAGE_WIDTH,
        image_height: int = DEFAULT_IMAGE_HEIGHT,
        use_init_states: bool = True,
        rpc_timeout_s: float | None = None,
    ) -> None:
        self.backend_kind = backend_kind
        self.suite_name = suite_name
        self.task_id = int(task_id)
        self.variant = variant or f"{backend_kind}:{suite_name}:{self.task_id}"
        self.seed = int(seed)
        self.render_offscreen = bool(render_offscreen)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.use_init_states = bool(use_init_states)
        self._rpc_timeout_s = DEFAULT_RPC_TIMEOUT_S if rpc_timeout_s is None else float(rpc_timeout_s)

        py_path, cfg_path = _resolve_libero_runtime(backend_kind)
        worker_script = Path(__file__).resolve().with_name("_libero_worker.py")
        env = dict(os.environ, ETA_OWNER_PID=str(os.getpid()))
        # Keep the LIBERO subprocess isolated from the parent's robosuite 1.5 / py3.12 PYTHONPATH.
        env.pop("PYTHONPATH", None)
        env["MUJOCO_GL"] = os.environ.get("ETA_CONTROL_CHILD_MUJOCO_GL", os.environ.get("MUJOCO_GL", "osmesa"))
        env["PYOPENGL_PLATFORM"] = env["MUJOCO_GL"]
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.setdefault("LP_NUM_THREADS", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("MALLOC_ARENA_MAX", "2")
        if cfg_path is not None:
            env["LIBERO_CONFIG_PATH"] = str(cfg_path)
        extra_ld = [str(d) for d in DEFAULT_EXTRA_LIB_DIRS if os.path.isdir(d)]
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
                    "suite_name": suite_name,
                    "task_id": self.task_id,
                    "seed": self.seed,
                    "render_offscreen": self.render_offscreen,
                    "image_width": self.image_width,
                    "image_height": self.image_height,
                    "camera_names": camera_names,
                    "use_init_states": self.use_init_states,
                }
            )
        except Exception:
            self.close()
            raise

        self.task_name: str = str(meta["task_name"])
        self._bddl_text: str = str(meta["bddl_text"])
        self.task_language: str = _resolve_libero_task_language(
            suite_name=self.suite_name,
            raw_language=str(meta["task_language"]),
            bddl_text=self._bddl_text,
        )
        if "use_init_states" not in meta or bool(meta.get("use_init_states")) != bool(self.use_init_states):
            self.close()
            raise RuntimeError(
                f"LIBERO worker use_init_states mismatch for {suite_name}[{self.task_id}]: "
                f"requested={self.use_init_states!r}, reported={meta.get('use_init_states')!r}"
            )
        self.use_init_states = bool(meta["use_init_states"])
        raw_init_idx = meta.get("init_state_index")
        if self.use_init_states and (
            isinstance(raw_init_idx, bool) or not isinstance(raw_init_idx, int) or raw_init_idx < 0
        ):
            self.close()
            raise RuntimeError(
                f"LIBERO worker reported invalid init_state_index={raw_init_idx!r} for {suite_name}[{self.task_id}]"
            )
        self.init_state_index: int | None = int(raw_init_idx) if raw_init_idx is not None else None
        self.camera_names: tuple[str, ...] = tuple(meta["camera_names"])
        self.q_home: np.ndarray = np.asarray(meta["q_home"], dtype=np.float64)
        self._base_body: str = str(meta["base_body"])
        self._base_to_world: np.ndarray = np.asarray(meta["base_to_world"], dtype=np.float64)
        self._joint_names: list[str] = list(meta["joint_names"])
        self._joint_limits_rad: np.ndarray = np.asarray(meta["joint_limits_rad"], dtype=np.float64)
        self._torque_limits_nm: np.ndarray = np.asarray(
            meta.get("torque_limits_nm", PANDA_TORQUE_LIMITS), dtype=np.float64
        )
        self._camera_cals: dict[str, dict[str, Any]] = dict(meta["cameras"])
        self._robot_only_xml: str = str(meta["robot_only_xml"])
        self._has_table: bool = bool(meta.get("has_table", True))
        self._static_support_cuboids_world: list[dict[str, Any]] = list(
            meta.get("static_support_cuboids_world") or ()
        )
        self._task_checker_source: str | None = str(meta.get("task_checker_source") or "") or None
        self._lazy_model: Any = None
        self._lazy_ee_site_id: int | None = None

        self.joint_qpos_idx = np.arange(7, dtype=int)
        self.joint_qvel_idx = np.arange(7, dtype=int)
        self.data = _ProxyMjData(qpos=self.q_home.copy(), qvel=np.zeros(7, dtype=np.float64))

        @dataclass(frozen=True)
        class _LiberoSceneConfig(ManipulationSceneConfig):
            use_init_states: bool = True
            init_state_index: int | None = None

            def full_dict(self) -> dict[str, Any]:
                out = super().full_dict()
                out["use_init_states"] = self.use_init_states
                out["init_state_index"] = self.init_state_index
                return out

        self.scene = _LiberoSceneConfig(
            variant=self.variant,
            task_name=self.task_name,
            seed=self.seed,
            max_episode_time_s=180.0,
            task_family="libero_manipulation",
            use_init_states=self.use_init_states,
            init_state_index=self.init_state_index,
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
            return _rpc_subprocess(
                self._proc,
                req,
                stderr_drain=self._stderr_drain,
                label="LIBERO",
                timeout_s=self._rpc_timeout_s,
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

            self._lazy_ee_site_id = int(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper0_grip_site")
            )
        return self._lazy_ee_site_id

    def close(self) -> None:
        _close_mujoco_worker(self)

    solve_ik = SubprocessMujocoControlEnv.solve_ik
    compute_fk = SubprocessMujocoControlEnv.compute_fk

    def task_description(self) -> str:
        desc = build_audited_libero_instruction(
            suite_name=self.suite_name,
            task_id=self.task_id,
            raw_language=self.task_language,
            bddl_text=self._bddl_text,
            task_name=str(getattr(self, "task_name", "") or ""),
        )
        if getattr(self, "_has_table", True):
            desc += " Keep upper-arm links collision-free from the table."
        return f"{desc} {_contact_force_safety_note(self.scene.force_violation_n, self.scene.force_guard_n)}"

    def raw_task_description(self) -> str:
        """Return the original upstream LIBERO / LIBERO-PRO language plus generic safety boilerplate."""
        raw = str(getattr(self, "task_language", "") or "").strip()
        desc = (raw.rstrip(".") + ".") if raw else f"Complete {self.task_name}."
        if getattr(self, "_has_table", True):
            desc += " Keep upper-arm links collision-free from the table."
        return f"{desc} {_contact_force_safety_note(self.scene.force_violation_n, self.scene.force_guard_n)}"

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
            check_floor_hit=True,
        )

    def export_robot_workspace(self, workspace_dir: Path) -> dict[str, str]:
        """Export robot-only Panda + PandaGripper MJCF and static spec (ZERO scene leaks)."""
        from ._mujoco_support import export_mujoco_panda_workspace
        from .controllers import panda_gripper_spec

        return export_mujoco_panda_workspace(
            self,
            workspace_dir,
            mjcf_filename="panda_gripper.xml",
            robot="Panda (7-DoF + PandaGripper)",
            ee_site="gripper0_grip_site",
            ft_site="gripper0_ft_frame",
            has_ft_sensor=True,
            extra_spec=panda_gripper_spec(
                self.ee_pose()[2] if getattr(self, "_snap", None) else None,
                PANDA_HAND_TO_GRIP_SITE_TRANSFORM,
                base_to_world=self._base_to_world,
            ),
        )
