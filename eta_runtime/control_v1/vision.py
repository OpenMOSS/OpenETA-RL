"""Unified RGB-D capture inspection & geometry helpers shared by Sim, FR3, and Piper.

All 3D math delegates directly to ``robot_sdk.control_math`` (zero duplicated pinhole math).
Top-level imports stay strictly stdlib + NumPy so ``import robot_sdk as sdk`` never pulls
in heavy libraries (``PIL`` is imported lazily only when rendering/saving PNGs).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .control_math import (
    _capture_id,
    _load_rgb_array,
    camera_ray,
    intersect_plane,
    parse_manifest_camera,
    project_points,
    select_patch_depth_m,
    triangulate_rays,
    unproject_pixels,
    world_to_base,
)


def _resolve_latest_capture_id(obs_dir: Path) -> str:
    state_path = obs_dir / "state.json"
    if state_path.is_file():
        try:
            snap = json.loads(state_path.read_text(encoding="utf-8"))
            cid = snap.get("last_capture_id") or (snap.get("state") or {}).get("last_capture_id")
            cid = _capture_id(cid) if isinstance(cid, str) and cid else None
            if cid and (obs_dir / cid / "cameras.json").is_file():
                return cid
        except Exception:
            pass
    candidates = sorted(
        p.name for p in obs_dir.iterdir() if p.is_dir() and (p / "cameras.json").is_file()
    ) if obs_dir.is_dir() else []
    if not candidates:
        raise FileNotFoundError(f"no saved captures with cameras.json found under {obs_dir}")
    return candidates[-1]


class Region:
    """Cropped & zoomed view of a :class:`Frame` that remembers exact native pixel mapping.

    Save with ``.overlay_grid(...).save("work/zoom.png")`` and inspect natively via
    ``pi``'s ``read(path="work/zoom.png")``.
    """

    def __init__(
        self,
        frame: Frame,
        box: tuple[int, int, int, int],
        rgb: np.ndarray,
        zoom: int = 1,
    ) -> None:
        self.frame = frame
        self.box = box  # (x0, y0, x1, y1) half-open native pixel coordinates
        self.rgb = rgb
        self.zoom = int(zoom)
        self._overlay_rgb: np.ndarray | None = None

    @property
    def origin(self) -> tuple[int, int]:
        return (self.box[0], self.box[1])

    def to_native(self, uv_zoom: Sequence[float]) -> tuple[int, int]:
        """Map zoomed crop-local pixel ``(u_z, v_z)`` back to integer native ``(u, v)``."""
        u_z, v_z = float(uv_zoom[0]), float(uv_zoom[1])
        h_z, w_z = self.rgb.shape[:2]
        if not (-0.5 <= u_z <= w_z + 0.5 and -0.5 <= v_z <= h_z + 0.5):
            raise ValueError(
                f"Region pixel ({u_z:.1f}, {v_z:.1f}) outside crop-local bounds [0,{w_z})x[0,{h_z}); "
                "Region.at() takes crop-local zoomed pixels, use Frame.at(u_nat, v_nat) or Region.at_native(u_nat, v_nat) for native ruler coordinates."
            )
        x0, y0, x1, y1 = self.box
        u_nat = x0 + int(math.floor(max(0.0, u_z) / self.zoom))
        v_nat = y0 + int(math.floor(max(0.0, v_z) / self.zoom))
        u_nat = min(max(u_nat, x0), x1 - 1)
        v_nat = min(max(v_nat, y0), y1 - 1)
        return (u_nat, v_nat)

    def at_native(
        self,
        u_nat: float,
        v_nat: float,
        *,
        radius: int = 1,
        allow_hole_fill: bool = False,
    ) -> np.ndarray | None:
        """Unproject native pixel coordinates directly via the parent Frame."""
        return self.frame.at(u_nat, v_nat, radius=radius, allow_hole_fill=allow_hole_fill)

    def to_native_float(self, uv_zoom: Sequence[float]) -> tuple[float, float]:
        """Map zoomed pixel center ``(u_z, v_z)`` back to subpixel native coordinates."""
        u_z, v_z = float(uv_zoom[0]), float(uv_zoom[1])
        x0, y0, _, _ = self.box
        return (
            x0 + (u_z + 0.5) / self.zoom - 0.5,
            y0 + (v_z + 0.5) / self.zoom - 0.5,
        )

    def at(
        self,
        u_zoom: float,
        v_zoom: float,
        *,
        radius: int = 1,
        allow_hole_fill: bool = False,
    ) -> np.ndarray | None:
        """Foreground-protected 3D world point for a zoomed pixel in this region."""
        u_nat, v_nat = self.to_native((u_zoom, v_zoom))
        return self.frame.at(u_nat, v_nat, radius=radius, allow_hole_fill=allow_hole_fill)

    def overlay_grid(
        self,
        step: int = 20,
        *,
        marks: dict[str, Sequence[float]] | None = None,
        native_marks: dict[str, Sequence[float]] | None = None,
    ) -> Region:
        """Return a display copy with native-pixel coordinate rulers and optional labeled marks."""
        from PIL import Image, ImageDraw

        base = self._overlay_rgb if self._overlay_rgb is not None else self.rgb
        img = Image.fromarray(base.copy(), mode="RGB")
        draw = ImageDraw.Draw(img)
        x0, y0, x1, y1 = self.box
        h_z, w_z = base.shape[:2]
        step_i = max(1, int(step))

        first_u = ((x0 + step_i - 1) // step_i) * step_i
        for u_nat in range(first_u, x1, step_i):
            x_z = int(round((u_nat - x0) * self.zoom))
            if 0 <= x_z < w_z:
                draw.line([(x_z, 0), (x_z, h_z - 1)], fill=(255, 220, 60), width=1)
                draw.text((min(x_z + 2, max(0, w_z - 28)), 2), str(u_nat), fill=(255, 240, 80))

        first_v = ((y0 + step_i - 1) // step_i) * step_i
        for v_nat in range(first_v, y1, step_i):
            y_z = int(round((v_nat - y0) * self.zoom))
            if 0 <= y_z < h_z:
                draw.line([(0, y_z), (w_z - 1, y_z)], fill=(255, 220, 60), width=1)
                draw.text((2, min(y_z + 2, max(0, h_z - 12))), str(v_nat), fill=(255, 240, 80))

        def _draw_cross(x_px: float, y_px: float, label: str, color: tuple[int, int, int]) -> None:
            xi, yi = int(round(x_px)), int(round(y_px))
            draw.line([(xi - 6, yi), (xi + 6, yi)], fill=color, width=2)
            draw.line([(xi, yi - 6), (xi, yi + 6)], fill=color, width=2)
            draw.text((xi + 6, max(0, yi - 10)), str(label), fill=color)

        for lbl, uv in (marks or {}).items():
            _draw_cross(float(uv[0]), float(uv[1]), lbl, (0, 255, 128))
        for lbl, uv in (native_marks or {}).items():
            _draw_cross((float(uv[0]) - x0 + 0.5) * self.zoom - 0.5, (float(uv[1]) - y0 + 0.5) * self.zoom - 0.5, lbl, (80, 220, 255))

        out = Region(self.frame, self.box, self.rgb, zoom=self.zoom)
        out._overlay_rgb = np.asarray(img, dtype=np.uint8)
        return out

    def save(self, path: str | Path) -> str:
        """Write PNG for visual inspection via ``pi``'s ``read(path=...)`` and return path string."""
        from PIL import Image

        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        arr = self._overlay_rgb if self._overlay_rgb is not None else self.rgb
        Image.fromarray(arr, mode="RGB").save(dest)
        return str(dest)


class Frame:
    """Calibrated RGB-D observation frame loaded from ``obs/<capture_id>/``."""

    def __init__(
        self,
        *,
        capture_id: str,
        camera: str,
        rgb: np.ndarray,
        depth: np.ndarray | None,
        intrinsic: np.ndarray,
        camera_to_world: np.ndarray,
        pixel_offset: float,
        near_m: float,
        far_m: float | None,
        base_to_world: dict[str, np.ndarray],
        manifest: dict[str, Any],
    ) -> None:
        self.capture_id = capture_id
        self.camera = camera
        self.rgb = rgb
        self.depth = depth
        self.K = np.asarray(intrinsic, dtype=np.float64).reshape(3, 3)
        self.T = np.asarray(camera_to_world, dtype=np.float64).reshape(4, 4)
        self.pixel_offset = float(pixel_offset)
        self.near_m = float(near_m)
        self.far_m = far_m
        self.base_to_world = base_to_world
        self.manifest = manifest
        self.h, self.w = int(rgb.shape[0]), int(rgb.shape[1])

    @classmethod
    def open(
        cls,
        capture_id: str | None,
        camera: str,
        *,
        obs_dir: str | Path = "obs",
        strict_manifest: bool = True,
    ) -> Frame:
        """Load one camera frame from ``<obs_dir>/<capture_id>/`` (fails closed on missing convention when strict)."""
        root = Path(obs_dir)
        cid = _resolve_latest_capture_id(root) if capture_id is None else _capture_id(capture_id)
        cap_dir = root / cid
        manifest = json.loads((cap_dir / "cameras.json").read_text(encoding="utf-8"))
        parsed = parse_manifest_camera(manifest, camera, strict=strict_manifest)
        rgb = _load_rgb_array(cap_dir / f"{camera}_rgb.png", (parsed["height"], parsed["width"]))
        depth_path = cap_dir / f"{camera}_depth.npy"
        depth: np.ndarray | None = None
        if depth_path.is_file():
            depth = np.load(depth_path, allow_pickle=False)
            if depth.shape != (parsed["height"], parsed["width"]):
                raise ValueError(
                    f"depth shape {depth.shape} does not match manifest {(parsed['height'], parsed['width'])}"
                )
        return cls(
            capture_id=cid,
            camera=camera,
            rgb=rgb,
            depth=depth,
            intrinsic=parsed["intrinsic"],
            camera_to_world=parsed["camera_to_world"],
            pixel_offset=parsed["pixel_offset"],
            near_m=parsed["near_m"],
            far_m=parsed["far_m"],
            base_to_world=parsed["base_to_world"],
            manifest=manifest,
        )

    def _clamp_box(self, box: Sequence[int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = (int(v) for v in box)
        x0 = min(max(x0, 0), self.w - 1)
        y0 = min(max(y0, 0), self.h - 1)
        x1 = min(max(x1, x0 + 1), self.w)
        y1 = min(max(y1, y0 + 1), self.h)
        return (x0, y0, x1, y1)

    def crop_region(self, box: Sequence[int], zoom: int = 1) -> Region:
        """Crop half-open ``(x0, y0, x1, y1)`` and optionally nearest-neighbor upsample by integer ``zoom``."""
        zoom_i = int(zoom)
        if zoom_i < 1:
            raise ValueError(f"zoom must be >= 1, got {zoom}")
        x0, y0, x1, y1 = self._clamp_box(box)
        patch = self.rgb[y0:y1, x0:x1]
        if zoom_i > 1:
            patch = np.repeat(np.repeat(patch, zoom_i, axis=0), zoom_i, axis=1)
        return Region(self, (x0, y0, x1, y1), patch.copy(), zoom=zoom_i)

    def overlay_grid(
        self,
        step: int = 80,
        *,
        marks: dict[str, Sequence[float]] | None = None,
    ) -> Region:
        """Return full-frame display Region with native-pixel grid overlay ready for ``.save(...)``."""
        return self.crop_region((0, 0, self.w, self.h), zoom=1).overlay_grid(step=step, native_marks=marks)

    def at_detail(
        self,
        u: float,
        v: float,
        *,
        radius: int = 1,
        normalized: bool = False,
        allow_hole_fill: bool = False,
    ) -> dict[str, Any]:
        """Foreground-protected unprojection returning full diagnostic dict."""
        u_f = float(u) * (self.w - 1) if normalized else float(u)
        v_f = float(v) * (self.h - 1) if normalized else float(v)
        if not (math.isfinite(u_f) and math.isfinite(v_f)):
            raise ValueError("pixel coordinates must be finite")
        u_px, v_px = int(round(u_f)), int(round(v_f))
        if not (0 <= u_px < self.w and 0 <= v_px < self.h):
            raise ValueError(f"pixel ({u_px}, {v_px}) out of bounds ({self.w}x{self.h})")
        r = int(radius)
        if not (0 <= r <= 32):
            raise ValueError(f"radius must be in [0, 32], got {radius}")
        rgb_px = [int(c) for c in self.rgb[v_px, u_px, :3]]
        if self.depth is None:
            return {
                "pixel_xy": [u_px, v_px],
                "rgb": rgb_px,
                "depth_m": None,
                "world_pos_m": None,
                "valid": False,
                "center_valid": False,
                "depth_edge": False,
            }
        d_c = float(self.depth[v_px, u_px])
        center_valid = math.isfinite(d_c) and (d_c >= self.near_m) and (self.far_m is None or d_c <= self.far_m)
        if not center_valid and not allow_hole_fill:
            return {
                "pixel_xy": [u_px, v_px],
                "rgb": rgb_px,
                "depth_m": None,
                "world_pos_m": None,
                "valid": False,
                "center_valid": False,
                "depth_edge": False,
            }
        patch = self.depth[max(0, v_px - r) : min(self.h, v_px + r + 1), max(0, u_px - r) : min(self.w, u_px + r + 1)]
        mask = np.isfinite(patch) & (patch >= self.near_m)
        if self.far_m is not None:
            mask &= patch <= self.far_m
        valid_depths = patch[mask]
        if valid_depths.size == 0:
            return {
                "pixel_xy": [u_px, v_px],
                "rgb": rgb_px,
                "depth_m": None,
                "world_pos_m": None,
                "valid": False,
                "center_valid": False,
                "depth_edge": False,
            }
        z_m = select_patch_depth_m(valid_depths, d_c, min_depth_m=self.near_m, max_depth_m=self.far_m)
        patch_span = float(np.max(valid_depths) - np.min(valid_depths)) if valid_depths.size > 1 else 0.0
        xyz = unproject_pixels([u_px, v_px], z_m, self.K, self.T, pixel_offset=self.pixel_offset)
        return {
            "pixel_xy": [u_px, v_px],
            "rgb": rgb_px,
            "depth_m": float(z_m),
            "world_pos_m": xyz,
            "valid": True,
            "center_valid": bool(center_valid),
            "depth_edge": bool(patch_span > 0.04),
        }

    def at(
        self,
        u: float,
        v: float,
        *,
        radius: int = 1,
        normalized: bool = False,
        allow_hole_fill: bool = False,
    ) -> np.ndarray | None:
        """Foreground-protected world 3D point ``(3,)`` at pixel ``(u, v)``, or ``None`` if invalid."""
        detail = self.at_detail(u, v, radius=radius, normalized=normalized, allow_hole_fill=allow_hole_fill)
        return detail["world_pos_m"] if detail["valid"] else None

    def points(
        self,
        box: Sequence[int] | None = None,
        mask: np.ndarray | None = None,
        *,
        step: int = 1,
        return_uv: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Unproject valid depth pixels inside optional ``box`` and/or boolean ``mask``."""
        if self.depth is None:
            raise ValueError(f"camera {self.camera!r} has no depth array")
        step_i = max(1, int(step))
        x0, y0, x1, y1 = self._clamp_box(box) if box is not None else (0, 0, self.w, self.h)
        v_flat, u_flat = np.mgrid[y0:y1:step_i, x0:x1:step_i].reshape(2, -1)
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            if m.shape != (self.h, self.w):
                raise ValueError(f"mask shape {m.shape} must match frame {(self.h, self.w)}")
            keep = m[v_flat, u_flat]
            u_flat, v_flat = u_flat[keep], v_flat[keep]
        z = self.depth[v_flat, u_flat].astype(np.float64)
        valid = np.isfinite(z) & (z >= self.near_m)
        if self.far_m is not None:
            valid &= z <= self.far_m
        u_flat, v_flat, z = u_flat[valid], v_flat[valid], z[valid]
        uv = np.column_stack((u_flat, v_flat))
        pts = unproject_pixels(uv, z, self.K, self.T, pixel_offset=self.pixel_offset)
        return (pts, uv) if return_uv else pts

    def rgb_xyz(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return native RGB, world XYZ (m) and valid grids indexed by [v, u]."""
        points, uv = self.points(return_uv=True)
        xyz = np.full((self.h, self.w, 3), np.nan)
        valid = np.zeros((self.h, self.w), dtype=bool)
        u, v = uv.T
        xyz[v, u], valid[v, u] = points, True
        return self.rgb, xyz, valid

    def ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(origin_world_m, unit_dir_world)`` for native pixel ``(u, v)``."""
        return camera_ray([float(u), float(v)], self.K, self.T, pixel_offset=self.pixel_offset)

    def unproject(self, u: float, v: float, depth_m: float) -> np.ndarray:
        """Unproject native pixel ``(u, v)`` with explicit axial depth ``depth_m``."""
        return unproject_pixels([float(u), float(v)], float(depth_m), self.K, self.T, pixel_offset=self.pixel_offset)

    def intersect_plane(
        self,
        u: float,
        v: float,
        plane: float | Sequence[float] | np.ndarray,
        *,
        plane_point: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Intersect camera ray at ``(u, v)`` with horizontal ``z_m``, ``[nx,ny,nz,d]``, or ``(normal, plane_point)``."""
        origin, direction = self.ray(u, v)
        return intersect_plane(origin, direction, plane, plane_point=plane_point)

    def project(self, world_xyz: Sequence[float] | np.ndarray, *, radius: int = 1) -> dict[str, Any]:
        """Project a world 3D point into pixel coordinates and compare against measured depth if available."""
        uv, z_pred, in_front = project_points(world_xyz, self.K, self.T, pixel_offset=self.pixel_offset)
        u_f, v_f = float(uv[0]), float(uv[1])
        z_p = float(z_pred)
        in_bounds = bool(in_front) and (0.0 <= u_f <= self.w - 1) and (0.0 <= v_f <= self.h - 1)
        meas_depth: float | None = None
        if in_bounds and self.depth is not None:
            det = self.at_detail(u_f, v_f, radius=radius, allow_hole_fill=False)
            meas_depth = det["depth_m"]
        return {
            "uv": np.array([u_f, v_f], dtype=np.float64),
            "pred_depth_m": z_p,
            "meas_depth_m": meas_depth,
            "depth_err_m": None if meas_depth is None else float(meas_depth - z_p),
            "in_front": bool(in_front),
            "in_bounds": in_bounds,
        }

    def to_base(self, world_xyz: Sequence[float] | np.ndarray, *, arm: str = "arm") -> np.ndarray:
        """Convert world 3D point(s) into the specified arm's robot-base frame."""
        if arm in self.base_to_world:
            T_bw = self.base_to_world[arm]
        elif len(self.base_to_world) == 1:
            T_bw = next(iter(self.base_to_world.values()))
        else:
            raise KeyError(f"arm {arm!r} not in base_to_world keys {sorted(self.base_to_world)}")
        return world_to_base(world_xyz, T_bw)


def load_capture(
    camera: str,
    capture_id: str | None = None,
    *,
    obs_dir: str | Path = "obs",
    strict_manifest: bool = True,
) -> Frame:
    """Load one calibrated camera :class:`Frame` from ``<obs_dir>/<capture_id>/``."""
    return Frame.open(capture_id, camera, obs_dir=obs_dir, strict_manifest=strict_manifest)


def load_all(
    capture_id: str | None = None,
    *,
    obs_dir: str | Path = "obs",
    strict_manifest: bool = True,
) -> dict[str, Frame]:
    """Load all calibrated cameras present in one capture (never mixing across captures)."""
    root = Path(obs_dir)
    cid = _resolve_latest_capture_id(root) if capture_id is None else _capture_id(capture_id)
    manifest = json.loads((root / cid / "cameras.json").read_text(encoding="utf-8"))
    cameras = manifest.get("cameras") or {}
    return {
        cname: Frame.open(cid, cname, obs_dir=root, strict_manifest=strict_manifest)
        for cname in cameras
    }


def fit_circle_2d(xy: Sequence[Sequence[float]]) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit one circle to planar points. Return center, radius and signed radial errors (distance minus radius)."""
    points = np.asarray(xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("expected at least three finite 2D points")
    origin = points.mean(axis=0)
    u = points - origin
    design = np.column_stack((2 * u, np.ones(len(u))))
    sol, _, rank, _ = np.linalg.lstsq(design, np.sum(u * u, axis=1), rcond=None)
    if rank < 3:
        raise ValueError("circle requires non-collinear points")
    radius = math.sqrt(sol[2] + sol[:2] @ sol[:2])
    return origin + sol[:2], radius, np.linalg.norm(u - sol[:2], axis=1) - radius


def triangulate(
    frame_a: Frame,
    uv_a: Sequence[float],
    frame_b: Frame,
    uv_b: Sequence[float],
) -> dict[str, Any]:
    """Triangulate a 3D world point from two calibrated camera pixels."""
    oa, da = frame_a.ray(float(uv_a[0]), float(uv_a[1]))
    ob, db = frame_b.ray(float(uv_b[0]), float(uv_b[1]))
    res = triangulate_rays([oa, ob], [da, db])
    pa = frame_a.project(res["point_m"])
    pb = frame_b.project(res["point_m"])
    res["reproj_err_px"] = {
        frame_a.camera: float(np.linalg.norm(pa["uv"] - np.asarray(uv_a, dtype=np.float64))),
        frame_b.camera: float(np.linalg.norm(pb["uv"] - np.asarray(uv_b, dtype=np.float64))),
    }
    return res


def project_check(
    points_world: dict[str, Sequence[float]],
    *,
    capture_id: str | None = None,
    obs_dir: str | Path = "obs",
    save_path: str | Path | None = None,
    strict_manifest: bool = True,
) -> dict[str, Any]:
    """Project named world 3D points across all cameras in a capture and optionally save a side-by-side PNG."""
    frames = load_all(capture_id, obs_dir=obs_dir, strict_manifest=strict_manifest)
    report: dict[str, dict[str, Any]] = {}
    per_cam_marks: dict[str, dict[str, Sequence[float]]] = {c: {} for c in frames}
    for name, xyz in points_world.items():
        report[name] = {}
        for cname, fr in frames.items():
            proj = fr.project(xyz)
            report[name][cname] = {
                "uv": [round(float(proj["uv"][0]), 2), round(float(proj["uv"][1]), 2)]
                if np.all(np.isfinite(proj["uv"]))
                else None,
                "pred_depth_m": round(proj["pred_depth_m"], 4),
                "meas_depth_m": None if proj["meas_depth_m"] is None else round(proj["meas_depth_m"], 4),
                "depth_err_m": None if proj["depth_err_m"] is None else round(proj["depth_err_m"], 4),
                "in_bounds": proj["in_bounds"],
            }
            if proj["in_bounds"]:
                per_cam_marks[cname][name] = proj["uv"]

    saved: str | None = None
    if save_path is not None and frames:
        from PIL import Image, ImageDraw

        tiles = []
        for cname, fr in frames.items():
            reg = fr.overlay_grid(step=max(40, fr.w // 8), marks=per_cam_marks[cname])
            arr = reg._overlay_rgb if reg._overlay_rgb is not None else reg.rgb
            im = Image.fromarray(arr, mode="RGB")
            draw = ImageDraw.Draw(im)
            draw.rectangle([(0, 0), (min(220, im.width), 20)], fill=(20, 20, 20))
            draw.text((6, 4), f"{cname} ({fr.capture_id})", fill=(255, 255, 255))
            tiles.append(im)
        target_h = min(t.height for t in tiles)
        resized = [
            t if t.height == target_h else t.resize((max(1, round(t.width * target_h / t.height)), target_h))
            for t in tiles
        ]
        canvas = Image.new("RGB", (sum(t.width for t in resized), target_h), (0, 0, 0))
        x_cur = 0
        for t in resized:
            canvas.paste(t, (x_cur, 0))
            x_cur += t.width
        dest = Path(save_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(dest)
        saved = str(dest)

    return {"capture_id": next(iter(frames.values())).capture_id if frames else capture_id, "points": report, "saved_path": saved}


__all__ = [
    "Frame",
    "Region",
    "fit_circle_2d",
    "load_all",
    "load_capture",
    "project_check",
    "triangulate",
]
