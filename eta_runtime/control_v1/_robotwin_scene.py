"""Pose conversions, camera capture, and support geometry for the RoboTwin worker."""

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from ._subprocess_env import _validate_render_resolution
else:
    from _subprocess_env import _validate_render_resolution


def _quat_wxyz_to_rot(q_wxyz: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("quaternion norm is zero")
    q = q / n
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _pose7_to_mat4(pose7: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(pose7, dtype=np.float64).reshape(7)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3], T[:3, 3] = _quat_wxyz_to_rot(p[3:7]), p[:3]
    return T


def _mat4_to_pose7(T: np.ndarray) -> list[float]:
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    return [float(v) for v in (*T[:3, 3], w, x, y, z)]


def _pack_image(image: np.ndarray) -> tuple[bytes, tuple[int, ...], str]:
    return image.tobytes(), tuple(int(d) for d in image.shape), str(image.dtype)


def _table_slab(vmin: np.ndarray, vmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dims = vmax - vmin
    center = 0.5 * (vmin + vmax)
    if dims[2] > 0.25:  # Keep the tabletop when a mesh or AABB includes legs.
        center[2] = float(vmax[2]) - 0.04
        dims[2] = 0.08
    return center, dims


class _RoboTwinSceneMixin:
    _custom_cap_cam: Any = None
    _custom_cap_size: tuple[int, int] | None = None

    def camera_calibration(self, camera_name: str, *, capture_cam: Any = None) -> dict[str, Any]:
        cam = self._cam_entities[camera_name] if capture_cam is None else capture_cam
        K = np.asarray(cam.get_intrinsic_matrix(), dtype=np.float64)
        # Convert the SAPIEN OpenGL model matrix to OpenCV optical axes.
        T_c2w = np.asarray(cam.get_model_matrix(), dtype=np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])
        near = getattr(cam, "near", None)
        far = getattr(cam, "far", None)
        cal = {
            "width": int(cam.width),
            "height": int(cam.height),
            "fovy_deg": round(float(np.rad2deg(cam.fovy)), 4),
            **({"near_m": round(float(near), 6)} if near is not None else {}),
            **({"far_m": round(float(far), 6)} if far is not None else {}),
            "mounted_on": "world",
            "intrinsic": (np.round(K, 6) if capture_cam is None else K).tolist(),
            "camera_to_world": (np.round(T_c2w, 6) if capture_cam is None else T_c2w).tolist(),
        }
        for arm, key in (("left", "camera_to_left_base"), ("right", "camera_to_right_base")):
            cal[key] = np.round(np.linalg.inv(self._base_to_world(arm)) @ T_c2w, 6).tolist()
        cal["optical_convention"] = "OpenCV: +x right, +y down, +z forward; depth[row, col] in metres"
        if camera_name in ("left_camera", "right_camera"):
            arm = "left" if camera_name == "left_camera" else "right"
            cal["mounted_on"] = f"{arm}_wrist"
            T_tcp2w = _pose7_to_mat4(self._tcp_pose(arm))
            cal["camera_to_tcp"] = np.round(np.linalg.inv(T_tcp2w) @ T_c2w, 6).tolist()
            cal["dynamic_pose_note"] = (
                f"Wrist camera moves with {arm} arm TCP; observe(point_queries=...) always uses live camera pose."
            )
        return cal

    def _remove_custom_capture_camera(self) -> None:
        if self._custom_cap_cam is not None:
            self.scene.remove_camera(self._custom_cap_cam)
            self._custom_cap_cam = None
            self._custom_cap_size = None

    def _custom_capture_camera(self, source: Any, size: tuple[int, int]) -> Any:
        if self._custom_cap_size != size:
            self._remove_custom_capture_camera()
            self._custom_cap_cam = self.scene.add_camera(
                "eta_custom_capture", *size, source.fovy, source.near, source.far,
            )
            self._custom_cap_size = size
        cam = self._custom_cap_cam
        cam.entity.set_pose(source.entity.get_pose() * source.local_pose)
        cam.near, cam.far = source.near, source.far
        cam.set_fovy(source.fovy, compute_x=True)
        self.scene.update_render()
        return cam

    def render_cameras(
        self, camera_names: tuple[str, ...] | list[str] | None = None,
        *, resolution: tuple[int, int] | None = None,
    ) -> tuple[dict[str, tuple[bytes, tuple[int, int, int], str, bytes, tuple[int, int], str]], dict[str, dict[str, Any]]]:
        resolution = _validate_render_resolution(resolution)
        names = self.camera_names if camera_names is None else camera_names
        self._task._update_render()
        if not self.render_offscreen:
            return {}, {c: self.camera_calibration(c) for c in names}
        out: dict[str, Any] = {}
        cals: dict[str, dict[str, Any]] = {}
        for name in names:
            cam = self._cam_entities[name]
            capture_cam = None
            if resolution is not None and resolution != (cam.width, cam.height):
                capture_cam = cam = self._custom_capture_camera(cam, resolution)
            cam.take_picture()
            rgba = np.asarray(cam.get_picture("Color"))
            rgb = np.ascontiguousarray((rgba[..., :3] * 255.0).clip(0, 255).astype(np.uint8))
            pos = np.asarray(cam.get_picture("Position"))
            depth_m = np.ascontiguousarray((-pos[..., 2]).astype(np.float32))
            depth_m[pos[..., 3] >= 1] = np.nan
            out[name] = (*_pack_image(rgb), *_pack_image(depth_m))
            if capture_cam is None:
                cals[name] = self.camera_calibration(name)
            else:
                cals[name] = self.camera_calibration(name, capture_cam=capture_cam)
        return out, cals

    def _extract_static_support_cuboids_world(self) -> list[dict[str, Any]]:
        """Extract world-frame tabletop support cuboids from SAPIEN actors."""
        task_table = getattr(self._task, "table", None)
        candidates = [] if task_table is None else [task_table]
        seen_ids = {id(actor) for actor in candidates}
        if callable(get_actors := getattr(self.scene, "get_all_actors", None)):
            for actor in get_actors():
                name = str(getattr(actor, "get_name", lambda: "")() or "").lower()
                if "table" in name and id(actor) not in seen_ids:
                    seen_ids.add(id(actor))
                    candidates.append(actor)

        cuboids: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        def emit(name: str, center: np.ndarray, dims: np.ndarray, quat: list[float]) -> None:
            while name in seen_names:
                name = f"{name}_{len(seen_names)}"
            seen_names.add(name)
            cuboids.append({
                "name": name,
                "center_m": [float(v) for v in center],
                "dims_m": [float(v) for v in dims],
                "quat_wxyz": quat,
            })

        for ent_idx, ent in enumerate(candidates):
            try:
                ep = ent.get_pose()
                T_ent = _pose7_to_mat4([*ep.p, *ep.q])
            except Exception:
                continue
            base_name = str(getattr(ent, "get_name", lambda: "")() or f"table_{ent_idx}").strip()
            shapes = []
            if callable(get_comps := getattr(ent, "get_components", None)):
                for comp in get_comps():
                    if callable(get_shapes := getattr(comp, "get_collision_shapes", None)):
                        shapes.extend(get_shapes())
            if not shapes and callable(get_shapes := getattr(ent, "get_collision_shapes", None)):
                shapes.extend(get_shapes())

            before = len(cuboids)
            for shape_idx, shape in enumerate(shapes):
                try:
                    lp = shape.get_local_pose()
                    T_loc = _pose7_to_mat4([*lp.p, *lp.q])
                except Exception:
                    T_loc = np.eye(4, dtype=np.float64)
                T_w = T_ent @ T_loc
                half = getattr(shape, "half_size", None)
                if half is None and callable(getattr(shape, "get_half_lengths", None)):
                    half = shape.get_half_lengths()
                if half is not None:
                    dims = 2.0 * np.asarray(half, dtype=np.float64).reshape(3)
                    center = T_w[:3, 3]
                else:
                    if getattr(shape, "vertices", None) is None:
                        continue
                    verts = np.asarray(shape.vertices, dtype=np.float64).reshape(-1, 3)
                    if not verts.size:
                        continue
                    scale = getattr(shape, "scale", None)
                    if scale is not None:
                        verts = verts * np.asarray(scale, dtype=np.float64).reshape(1, 3)
                    local_center, dims = _table_slab(verts.min(axis=0), verts.max(axis=0))
                    center = (T_w @ np.append(local_center, 1.0))[:3]
                if np.any(~np.isfinite(dims)) or np.any(dims > 5.0):
                    continue
                if dims[0] < 0.1 or dims[1] < 0.1 or dims[2] < 0.005:
                    continue
                if dims[0] < 0.15 and dims[1] < 0.15 and dims[2] > 0.25:
                    continue
                name = f"{base_name}_{shape_idx}" if len(shapes) > 1 else base_name
                emit(name, center, dims, _mat4_to_pose7(T_w)[3:])
            if len(cuboids) != before:
                continue
            for method in ("compute_world_aabb", "get_global_aabb"):
                if not callable(get_aabb := getattr(ent, method, None)):
                    continue
                try:
                    aabb = np.asarray(get_aabb(), dtype=np.float64).reshape(2, 3)
                except Exception:
                    continue
                if np.all(np.isfinite(aabb)):
                    center, dims = _table_slab(*aabb)
                    if dims[0] >= 0.1 and dims[1] >= 0.1 and dims[2] >= 0.005 and np.all(dims <= 5.0):
                        emit(base_name, center, dims, [1.0, 0.0, 0.0, 0.0])
                break
        return cuboids
