"""Deterministic scene decoding and construction for the Robosuite Wipe worker."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from robosuite.environments.manipulation.wipe import DEFAULT_WIPE_CONFIG, Wipe

def _float_tuple(values: Iterable[Any]) -> tuple[float, ...]:
    return tuple(map(float, values))


def _xml_vector(values: Iterable[float], precision: int = 5) -> str:
    return " ".join(f"{value:.{precision}f}" for value in values)


@dataclass(frozen=True)
class _WorkerObstacleSpec:
    name: str
    pos: tuple[float, float, float]
    half_size: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    kind: str


@dataclass(frozen=True)
class _WorkerSceneConfig:
    variant: str
    seed: int
    table_z: float
    table_height_offset: float
    force_min_n: float
    force_max_n: float
    force_violation_n: float
    force_guard_n: float
    obstacles: tuple[_WorkerObstacleSpec, ...]
    region1_centers: tuple[tuple[float, float, float], ...]
    region2_centers: tuple[tuple[float, float, float], ...]
    marker_radius_m: float = 0.022
    max_episode_time_s: float = 120.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "_WorkerSceneConfig":
        obstacles = tuple(
            _WorkerObstacleSpec(
                name=str(obs["name"]),
                pos=_float_tuple(obs["pos"]), half_size=_float_tuple(obs["half_size"]),
                rgba=_float_tuple(obs["rgba"]), kind=str(obs["kind"]),
            )
            for obs in raw["obstacles"]
        )
        return cls(
            variant=str(raw["variant"]), seed=int(raw["seed"]),
            table_z=float(raw["table_z"]), table_height_offset=float(raw["table_height_offset"]),
            force_min_n=float(raw["force_min_n"]),
            force_max_n=float(raw["force_max_n"]),
            force_violation_n=float(raw["force_violation_n"]),
            force_guard_n=float(raw["force_guard_n"]),
            obstacles=obstacles,
            region1_centers=tuple(map(_float_tuple, raw["region1_centers"])),
            region2_centers=tuple(map(_float_tuple, raw["region2_centers"])),
            marker_radius_m=float(raw.get("marker_radius_m", 0.022)),
            max_episode_time_s=float(raw.get("max_episode_time_s", cls.max_episode_time_s)),
        )


class _ObstacleWipe(Wipe):
    """Minimal robosuite Wipe subclass that injects deterministic markers & A/B/C static obstacles."""

    def __init__(self, scene_config: _WorkerSceneConfig, **kwargs: Any) -> None:
        self._scene_config = scene_config
        task_cfg = copy.deepcopy(DEFAULT_WIPE_CONFIG)
        task_cfg.update({
            "table_full_size": [0.50, 0.80, 0.05], "table_offset": [0.15, 0.0, float(scene_config.table_z)],
            "table_height": 0.0, "table_height_std": 0.0,
            "table_friction": [0.15, 0.005, 0.0001], "table_friction_std": 0.0,
            "num_markers": len(scene_config.region1_centers) + len(scene_config.region2_centers),
            "line_width": float(scene_config.marker_radius_m * 2.0),
            "two_clusters": True, "early_terminations": False, "use_contact_obs": True,
            "pressure_threshold": scene_config.force_min_n,
            "pressure_threshold_max": scene_config.force_max_n,
        })
        super().__init__(task_config=task_cfg, **kwargs)

    def _load_model(self) -> None:
        super()._load_model()
        worldbody = self.model.worldbody
        self._obstacle_geom_names: list[str] = []
        for obs in self._scene_config.obstacles:
            body_el = ET.Element("body", name=f"{obs.name}_body", pos=_xml_vector(obs.pos))
            geom_name = f"{obs.name}_geom"
            ET.SubElement(
                body_el, "geom", name=geom_name, type="box",
                size=_xml_vector(obs.half_size), rgba=_xml_vector(obs.rgba, 3),
                group="1", contype="1", conaffinity="1",
                friction="0.6 0.005 0.0001", solref="0.015 1.0", solimp="0.9 0.95 0.001",
            )
            worldbody.append(body_el)
            self._obstacle_geom_names.append(geom_name)

        for geom in worldbody.iter("geom"):
            gname = geom.get("name") or ""
            if gname == "table_collision" or "wiping_surface" in gname or "wiping_corner" in gname:
                geom.set("solref", "0.045 1.0")
                geom.set("solimp", "0.80 0.95 0.008")

    def _reset_internal(self) -> None:
        super()._reset_internal()
        scene = self._scene_config
        all_centers = list(scene.region1_centers) + list(scene.region2_centers)
        n_r1 = len(scene.region1_centers)
        markers = self.model.mujoco_arena.markers
        self.sim.forward()
        for idx, (marker, center) in enumerate(zip(markers, all_centers)):
            body_id = self.sim.model.body_name2id(marker.root_body)
            parent_id = int(self.sim.model._model.body_parentid[body_id])
            parent_xpos = np.asarray(self.sim.data._data.xpos[parent_id], dtype=np.float64)
            world_pos = np.array([center[0], center[1], scene.table_z + 0.002], dtype=np.float64)
            self.sim.model.body_pos[body_id] = world_pos - parent_xpos
            vis_id = self.sim.model.geom_name2id(marker.visual_geoms[0])
            rgba = [0.12, 0.42, 0.88, 0.98] if idx < n_r1 else [0.08, 0.65, 0.55, 0.98]
            self.sim.model.geom_rgba[vis_id] = np.array(rgba, dtype=np.float32)
        self.sim.forward()
