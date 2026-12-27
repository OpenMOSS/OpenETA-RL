"""The supported cuRobo collision primitives, in robot base coordinates."""

from dataclasses import dataclass, field

import numpy as np

from .types import DeviceCfg, Pose, _array


def _coerce_real_floats(value, expected_len: int, label: str) -> list[float]:
    raw = _array(value)
    if (
        not np.issubdtype(raw.dtype, np.number)
        or np.issubdtype(raw.dtype, np.complexfloating)
        or raw.dtype == np.bool_
    ):
        raise ValueError(f"{label} must be {expected_len} real finite floats, got dtype={raw.dtype}")
    vals = raw.astype(np.float64, copy=False).reshape(-1)
    if vals.size != expected_len or not bool(np.all(np.isfinite(vals))):
        raise ValueError(f"{label} must be {expected_len} real finite floats, got shape={vals.shape}")
    return [float(v) for v in vals.tolist()]


def _coerce_obstacle_pose(pose):
    if pose is None:
        return None
    if isinstance(pose, Pose):
        if pose.position is None or pose.position.shape != (1, 3):
            raise ValueError(
                f"Obstacle Pose must have single position of shape (1, 3), got {None if pose.position is None else tuple(pose.position.shape)}"
            )
        return _coerce_real_floats(pose.to_list(), 7, "Obstacle pose")
    return _coerce_real_floats(pose, 7, "Obstacle pose")


@dataclass
class Material:
    metallic: float = 0.0
    roughness: float = 0.4


@dataclass
class Obstacle:
    name: str
    pose: list[float] | Pose | None = None
    scale: list[float] | None = None
    color: list[float] | None = None
    texture_id: str | None = None
    texture: str | None = None
    material: Material = field(default_factory=Material)
    device_cfg: DeviceCfg = field(default_factory=DeviceCfg)

    def __post_init__(self):
        self.pose = _coerce_obstacle_pose(self.pose)


@dataclass
class Cuboid(Obstacle):
    dims: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def __post_init__(self):
        super().__post_init__()
        if self.pose is None:
            raise ValueError("Cuboid Obstacle requires pose ([x, y, z, qw, qx, qy, qz] or Pose)")


@dataclass
class Sphere(Obstacle):
    radius: float = 0.0
    position: list[float] | None = None

    def __post_init__(self):
        if (self.position is None and self.pose is not None
                and not isinstance(self.pose, Pose) and _array(self.pose).size == 3):
            self.position = self.pose
        if self.position is not None:
            pos = _coerce_real_floats(self.position, 3, "Sphere position")
            self.pose = [*pos, 1.0, 0.0, 0.0, 0.0]
        super().__post_init__()
        if self.pose is not None:
            self.position = self.pose[:3]


@dataclass
class Cylinder(Obstacle):
    radius: float = 0.0
    height: float = 0.0


@dataclass
class Capsule(Obstacle):
    radius: float = 0.0
    base: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tip: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


_KIND_CLASSES = (
    ("cuboid", Cuboid),
    ("sphere", Sphere),
    ("capsule", Capsule),
    ("cylinder", Cylinder),
)


@dataclass
class Scene:
    sphere: list[Sphere] | None = None
    cuboid: list[Cuboid] | None = None
    capsule: list[Capsule] | None = None
    cylinder: list[Cylinder] | None = None
    mesh: list | None = None
    voxel: list | None = None
    objects: list[Obstacle] | None = None

    def __post_init__(self):
        kinds = ("sphere", "cuboid", "capsule", "mesh", "cylinder", "voxel")
        for kind in kinds:
            if getattr(self, kind) is None:
                setattr(self, kind, [])
        if self.objects is None:
            self.objects = [obj for kind in kinds for obj in getattr(self, kind)]

    @staticmethod
    def create(data_dict):
        for kind in ("mesh", "voxel"):
            if data_dict.get(kind):
                raise ValueError("mesh and voxel obstacles are not supported")
        kwargs = {
            kind: [cls(name=name, **params) for name, params in data_dict[kind].items()]
            for kind, cls in _KIND_CLASSES
            if data_dict.get(kind)
        }
        return Scene(**kwargs)

    def add_obstacle(self, obstacle):
        for kind, cls in _KIND_CLASSES:
            if isinstance(obstacle, cls):
                getattr(self, kind).append(obstacle)
                self.objects.append(obstacle)
                return
        raise ValueError(f"unsupported obstacle type: {type(obstacle).__name__}")

    def remove_obstacle(self, name):
        for i, obstacle in enumerate(self.objects):
            if obstacle.name == name:
                self.objects.pop(i)
                for kind in ("sphere", "cuboid", "capsule", "mesh", "cylinder", "voxel"):
                    typed = getattr(self, kind)
                    for idx, candidate in enumerate(typed):
                        if candidate is obstacle:
                            del typed[idx]
                            break
                return
