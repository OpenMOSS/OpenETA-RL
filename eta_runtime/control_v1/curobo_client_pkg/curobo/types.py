"""NumPy representations of cuRobo's public pose and joint-state types."""

from dataclasses import dataclass, field, replace

import numpy as np


def _array(value, dtype=None):
    if isinstance(value, JointState):
        value = value.position
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _quat_to_matrix(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    mat = np.stack([
        np.stack([2 * (ww + xx) - 1, 2 * (xy - wz), 2 * (xz + wy)], axis=-1),
        np.stack([2 * (xy + wz), 2 * (ww + yy) - 1, 2 * (yz - wx)], axis=-1),
        np.stack([2 * (xz - wy), 2 * (yz + wx), 2 * (ww + zz) - 1], axis=-1),
    ], axis=-2)
    return mat.astype(q.dtype, copy=False)


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1).astype(np.result_type(q1.dtype, q2.dtype), copy=False)


@dataclass(frozen=True)
class DeviceCfg:
    device: str = "cpu"
    dtype: object = np.float32
    collision_geometry_dtype: object = np.float32
    collision_gradient_dtype: object = np.float32
    collision_distance_dtype: object = np.float32

    def to_device(self, data):
        return _array(data, self.dtype)


@dataclass
class JointLimits:
    joint_names: list[str]
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    jerk: np.ndarray
    effort: np.ndarray | None = None
    device_cfg: DeviceCfg = DeviceCfg()

    def __post_init__(self):
        for name in ("position", "velocity", "acceleration", "jerk", "effort"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, _array(value))

    @property
    def position_lower_limits(self):
        return self.position[0]

    @property
    def position_upper_limits(self):
        return self.position[1]


@dataclass
class Pose:
    position: np.ndarray | None = None
    quaternion: np.ndarray | None = None
    rotation: np.ndarray | None = None
    batch_size: int = 1
    name: str = "ee_link"
    normalize_rotation: bool = False

    def __post_init__(self):
        for name in ("position", "quaternion", "rotation"):
            if (value := getattr(self, name)) is not None:
                arr = _array(value)
                setattr(self, name, arr if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.float32))
        if (matrix := self.rotation) is not None and self.quaternion is None:
            # Select the best conditioned quaternion component for each rotation.
            xx, yy, zz = np.moveaxis(np.diagonal(matrix, axis1=-2, axis2=-1), -1, 0)
            xy, xz, yz = matrix[..., 0, 1], matrix[..., 0, 2], matrix[..., 1, 2]
            yx, zx, zy = matrix[..., 1, 0], matrix[..., 2, 0], matrix[..., 2, 1]
            diagonal = np.stack(
                [1 + xx + yy + zz, 1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz],
                axis=-1,
            )
            candidates = np.stack([
                np.stack([diagonal[..., 0], zy - yz, xz - zx, yx - xy], axis=-1),
                np.stack([zy - yz, diagonal[..., 1], xy + yx, xz + zx], axis=-1),
                np.stack([xz - zx, xy + yx, diagonal[..., 2], yz + zy], axis=-1),
                np.stack([yx - xy, xz + zx, yz + zy, diagonal[..., 3]], axis=-1),
            ], axis=-2)
            best = diagonal.argmax(axis=-1)
            quat = np.take_along_axis(candidates, best[..., None, None], axis=-2).squeeze(-2)
            self.quaternion = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(matrix.dtype, copy=False)
            self.quaternion = np.where(self.quaternion[..., :1] < 0, -self.quaternion, self.quaternion)
        if self.position is not None:
            self.position = np.atleast_2d(self.position)
            self.batch_size = len(self.position)
            if self.quaternion is None:
                self.quaternion = np.zeros(self.position.shape[:-1] + (4,), dtype=self.position.dtype)
                self.quaternion[..., 0] = 1
        if self.quaternion is not None:
            self.quaternion = np.atleast_2d(self.quaternion)
            if self.normalize_rotation:
                norm = np.linalg.norm(self.quaternion, axis=-1, keepdims=True)
                self.quaternion = np.where(norm > 1e-7, self.quaternion / np.where(norm > 1e-7, norm, 1.0), 0.0)
                self.quaternion = np.where(self.quaternion[..., :1] < 0, -self.quaternion, self.quaternion)

    @classmethod
    def from_list(cls, pose, device_cfg=DeviceCfg(), q_xyzw=False):
        values = device_cfg.to_device(pose)
        quaternion = values[[6, 3, 4, 5]] if q_xyzw else values[3:]
        return cls(values[:3], quaternion)

    @classmethod
    def from_batch_list(cls, pose, device_cfg=DeviceCfg(), q_xyzw=False):
        values = device_cfg.to_device(pose)
        quaternion = values[..., (6, 3, 4, 5)] if q_xyzw else values[..., 3:]
        return cls(values[..., :3], quaternion)

    @classmethod
    def from_numpy(cls, position, quaternion, device_cfg=DeviceCfg()):
        return cls(device_cfg.to_device(position), device_cfg.to_device(quaternion))

    @staticmethod
    def from_matrix(matrix):
        matrix = DeviceCfg().to_device(matrix)
        if matrix.ndim == 2:
            matrix = matrix.reshape(-1, 4, 4)
        return Pose(
            position=np.ascontiguousarray(matrix[..., :3, 3]),
            rotation=np.ascontiguousarray(matrix[..., :3, :3]),
            normalize_rotation=True,
        )

    @property
    def shape(self):
        return self.position.shape

    def to_list(self, q_xyzw=False):
        if not isinstance(q_xyzw, bool):
            raise TypeError(f"Pose.to_list(q_xyzw=...) expects bool, got {type(q_xyzw).__name__}")
        pos = self.position.squeeze().tolist()
        quat = self.quaternion.squeeze().tolist()
        if q_xyzw:
            return pos + [quat[1], quat[2], quat[3], quat[0]]
        return pos + quat

    tolist = to_list

    def get_matrix(self, out_matrix=None):
        if out_matrix is None:
            out_matrix = np.zeros(self.position.shape[:-1] + (4, 4), dtype=np.result_type(self.position, self.quaternion))
            out_matrix[..., 3, 3] = 1.0
        out_matrix[..., :3, 3] = self.position
        out_matrix[..., :3, :3] = _quat_to_matrix(self.quaternion)
        return out_matrix

    def inverse(self):
        q_inv = self.quaternion.copy()
        q_inv[..., 1:] = -q_inv[..., 1:]
        p_inv = -np.einsum("...ij,...j->...i", _quat_to_matrix(q_inv), self.position)
        return Pose(p_inv, q_inv)

    def multiply(self, other_pose, out_position=None, out_quaternion=None):
        if self.shape == other_pose.shape or (
            self.shape[0] == 1 and other_pose.shape[0] > 1 and len(other_pose.shape) == 2
        ):
            p3 = self.position + np.einsum("...ij,...j->...i", _quat_to_matrix(self.quaternion), other_pose.position)
            q3 = _quat_mul(self.quaternion, other_pose.quaternion)
            if out_position is not None:
                out_position[...] = p3
                p3 = out_position
            if out_quaternion is not None:
                out_quaternion[...] = q3
                q3 = out_quaternion
            return Pose(p3, q3)
        return Pose.from_matrix(self.get_matrix() @ other_pose.get_matrix())


_JOINT_TRAJECTORY_FIELDS = ("position", "velocity", "acceleration", "jerk")
_JOINT_ARRAY_FIELDS = (*_JOINT_TRAJECTORY_FIELDS, "dt", "knot", "knot_dt")


@dataclass
class JointState:
    position: np.ndarray
    velocity: np.ndarray | None = None
    acceleration: np.ndarray | None = None
    joint_names: list[str] | None = None
    jerk: np.ndarray | None = None
    device_cfg: DeviceCfg = DeviceCfg()
    dt: np.ndarray | None = None
    aux_data: dict = field(default_factory=dict)
    knot: np.ndarray | None = None
    knot_dt: np.ndarray | None = None
    control_space: object = None

    def __post_init__(self):
        for name in _JOINT_ARRAY_FIELDS:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, _array(value))

    @staticmethod
    def from_position(position, joint_names=None):
        position = _array(position)
        return JointState(position, np.zeros_like(position), np.zeros_like(position), joint_names,
                          np.zeros_like(position))

    @property
    def shape(self):
        return self.position.shape

    @property
    def ndim(self):
        return self.position.ndim

    def clone(self):
        return replace(
            self, joint_names=None if self.joint_names is None else list(self.joint_names), aux_data=dict(self.aux_data),
            **{name: value.copy() for name in _JOINT_ARRAY_FIELDS if (value := getattr(self, name)) is not None},
        )

    def unsqueeze(self, idx):
        return replace(self, **{
            name: np.expand_dims(value, idx) for name in (*_JOINT_TRAJECTORY_FIELDS, "knot")
            if (value := getattr(self, name)) is not None
        })

    def reorder(self, joint_names):
        if self.joint_names is None:
            raise ValueError("joint names are not specified in JointState")
        indices = [self.joint_names.index(name) for name in joint_names]
        reordered = self.clone()
        reordered.joint_names = list(joint_names)
        for name in (*_JOINT_TRAJECTORY_FIELDS, "knot"):
            value = getattr(reordered, name)
            if value is not None:
                setattr(reordered, name, np.ascontiguousarray(value[..., indices]))
        return reordered


class _BaseToolPose:
    def get_link_pose(self, link_name, make_contiguous=False):
        index = self.tool_frames.index(link_name)
        position = self.position[:, :, index, ...].reshape(-1, 3)
        quaternion = self.quaternion[:, :, index, ...].reshape(-1, 4)
        if make_contiguous:
            position, quaternion = np.ascontiguousarray(position), np.ascontiguousarray(quaternion)
        return Pose(position, quaternion, name=link_name)

    def __getitem__(self, idx):
        if isinstance(idx, str):
            return self.get_link_pose(idx)
        pos, quat = self.position[idx], self.quaternion[idx]
        if isinstance(idx, (int, np.integer)):
            pos, quat = pos[None], quat[None]
        return type(self)(self.tool_frames, pos, quat)

    def reorder_links(self, ordered_tool_frames):
        if not set(ordered_tool_frames).issubset(self.tool_frames):
            raise ValueError(f"Ordered link names {ordered_tool_frames} not a subset of {self.tool_frames}")
        if self.tool_frames == ordered_tool_frames:
            return self
        indices = [self.tool_frames.index(name) for name in ordered_tool_frames]
        return type(self)(
            list(ordered_tool_frames),
            np.ascontiguousarray(self.position[:, :, indices, ...]),
            np.ascontiguousarray(self.quaternion[:, :, indices, ...]),
        )


@dataclass
class ToolPose(_BaseToolPose):
    tool_frames: list[str]
    position: np.ndarray
    quaternion: np.ndarray

    def __post_init__(self):
        self.position = _array(self.position)
        self.quaternion = _array(self.quaternion)
        if (self.position.ndim != 4 or self.quaternion.shape != self.position.shape[:-1] + (4,)
                or self.position.shape[2:] != (len(self.tool_frames), 3)):
            raise ValueError("expected ToolPose arrays of shape [batch, horizon, links, 3/4]")

    def as_goal(self, ordered_tool_frames=None):
        frames = ordered_tool_frames or self.tool_frames
        indices = [self.tool_frames.index(frame) for frame in frames]
        return GoalToolPose(frames, self.position[:, :, indices, None, :],
                            self.quaternion[:, :, indices, None, :])


@dataclass
class GoalToolPose(_BaseToolPose):
    tool_frames: list[str]
    position: np.ndarray
    quaternion: np.ndarray

    def __post_init__(self):
        self.position = _array(self.position)
        self.quaternion = _array(self.quaternion)
        if (self.position.ndim != 5 or self.quaternion.shape != self.position.shape[:-1] + (4,)
                or self.position.shape[2] != len(self.tool_frames) or self.position.shape[-1] != 3):
            raise ValueError("expected GoalToolPose arrays of shape [batch, horizon, links, goals, 3/4]")

    @classmethod
    def from_poses(cls, pose_dict, ordered_tool_frames=None, num_goalset=1):
        frames = list(ordered_tool_frames or pose_dict)
        if not frames:
            raise ValueError("pose_dict cannot be empty")
        position = np.stack([pose_dict[f].position.reshape(-1, num_goalset, 3) for f in frames], axis=1)
        quaternion = np.stack([pose_dict[f].quaternion.reshape(-1, num_goalset, 4) for f in frames], axis=1)
        return cls(frames, position[:, None], quaternion[:, None])

    @property
    def batch_size(self):
        return self.position.shape[0]

    @property
    def horizon(self):
        return self.position.shape[1]

    @property
    def num_links(self):
        return len(self.tool_frames)

    @property
    def num_goalset(self):
        return self.position.shape[3]
