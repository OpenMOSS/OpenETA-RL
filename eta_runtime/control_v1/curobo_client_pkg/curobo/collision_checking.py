"""Episode RPC implementation of curobo.collision_checking."""

from ._rpc import _Config, _WorldSolver, _factory_config, _fk_joints
from .types import DeviceCfg, _array


class RobotCollisionCheckerCfg(_Config):
    @classmethod
    def load_from_config(
        cls,
        robot_config='franka.yml',
        scene_model=None,
        device_cfg=DeviceCfg(),
        num_envs=1,
        n_meshes=50,
        n_cuboids=50,
        collision_activation_distance=0.2,
        self_collision_activation_distance=0.0,
        max_collision_distance=1.0,
        scene_collision_checker=None,
        pose_weight=[1, 1, 1, 1],
    ):
        return _factory_config(cls, cls.load_from_config, locals(), robot_config, scene_model,
                               accepted=('robot_config', 'scene_model', 'device_cfg'))


class RobotCollisionChecker(_WorldSolver):
    def _check(self, q, env_query_idx, op="both"):
        if env_query_idx is not None and _array(env_query_idx).any():
            raise ValueError("only one collision environment is available")
        extra = {"attached_spheres": self._attached_spheres} if getattr(self, "_attached_spheres", None) else {}
        return self._call("check_collision", q_batch=_fk_joints(q), op=op, **extra)

    def validate(self, q, env_query_idx=None):
        return _array(self._check(q, env_query_idx, op="validate")["valid"], dtype=bool)

    def get_scene_self_collision_distance_from_joints(self, q, env_query_idx=None):
        result = self._check(q, env_query_idx, op="distances")
        return _array(result["scene_distance"]), _array(result["self_distance"])
