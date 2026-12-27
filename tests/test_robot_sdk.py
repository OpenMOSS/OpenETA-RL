"""CPU regressions for the opt-in SDK and custom controller protocol."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from eta_runtime import control_v1 as sdk
from eta_runtime.control_v1 import control_math as cm
from eta_runtime.control_v1 import worker
from eta_runtime.control_v1.controllers import panda_gripper_spec
from eta_runtime.landlock import robot_sdk_pythonpath_entries, stage_robot_sdk


@pytest.fixture
def capture(tmp_path):
    folder = tmp_path / "obs/call_052"
    folder.mkdir(parents=True)
    rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    depth = np.array([[1, 0, np.nan, 2], [np.inf, 3, 4, -1]], dtype=np.float32)
    Image.fromarray(rgb).save(folder / "wrist_rgb.png")
    np.save(folder / "wrist_depth.npy", depth)
    return folder, rgb, depth


@pytest.mark.parametrize("origin,offset", [("corner", 0.5), ("center", 0.0)])
def test_same_capture_alignment(capture, origin, offset, monkeypatch):
    folder, rgb, depth = capture
    monkeypatch.chdir(folder.parent.parent)
    transform = np.eye(4)
    transform[:3, 3] = [1, -2, 3]
    view = {
        "wh": [4, 2],
        "intrinsic": np.diag([2, 3, 1]).tolist(),
        "pixel_origin": origin,
        "camera_to_world": transform.tolist(),
    }
    (folder / "cameras.json").write_text(json.dumps({"cameras": {"wrist": view}}))
    before = {p: p.read_bytes() for p in folder.iterdir()}
    frame = sdk.load_all("obs/call_052")["wrist"]
    assert frame.capture_id == sdk.load_capture("wrist", "call_052").capture_id == "call_052"
    grid = sdk.unproject_capture("call_052", "wrist", as_grid=True, include_rgb=True)
    flat = sdk.unproject_capture("obs/call_052", "wrist", obs_dir=folder.parent, include_rgb=True)
    v, u = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, np.nan)
    xyz = np.stack(((u + offset) * z / 2 + 1, (v + offset) * z / 3 - 2, z + 3), axis=-1)
    for key, expected in {
        "rgb": rgb,
        "valid": valid,
        "depth_m": z,
        "world_pos_m": xyz,
        "pixel_xy": np.stack((u, v), axis=-1),
    }.items():
        np.testing.assert_allclose(grid[key], expected)
        np.testing.assert_allclose(flat[key], expected.reshape(-1, *expected.shape[2:]))
    for actual, expected in zip(frame.rgb_xyz(), (rgb, xyz, valid), strict=True):
        np.testing.assert_allclose(actual, expected)
    sampled = sdk.unproject_capture("obs/call_052", "wrist", [[1, 1], [0, 0], [1, 1]], include_rgb=True)
    for key in ("rgb", "world_pos_m", "valid"):
        np.testing.assert_equal(sampled[key], grid[key][[1, 0, 1], [3, 0, 3]])
    assert sdk.unproject_capture("call_052", "wrist", [], include_rgb=True)["rgb"].shape == (0, 3)
    pixels = [[1, 1], [2, 0], [0, 1]]
    sparse = sdk.unproject_capture("call_052", "wrist", pixels, normalized=False, include_rgb=True)
    for key in ("rgb", "world_pos_m", "valid"):
        np.testing.assert_equal(sparse[key], grid[key][[1, 0, 1], [1, 2, 0]])
    assert {p: p.read_bytes() for p in folder.iterdir()} == before

    # The loaded Frame is independent of subsequent disk changes. Depth-only reads need no RGB.
    png = folder / "wrist_rgb.png"
    png.unlink()
    assert "rgb" not in sdk.unproject_capture("call_052", "wrist")
    np.testing.assert_equal(frame.rgb_xyz()[0], rgb)
    Image.fromarray(rgb[:, :2]).save(png)
    with pytest.raises(ValueError, match="RGB shape"):
        sdk.unproject_capture("call_052", "wrist", include_rgb=True)


def test_frame_depth_limits_and_empty_masks(capture):
    folder, rgb, _ = capture
    view = {
        "wh": [4, 2],
        "intrinsic": np.eye(3).tolist(),
        "pixel_origin": "center",
        "camera_to_world": np.eye(4).tolist(),
        "near_m": 2,
        "far_m": 3,
    }
    (folder / "cameras.json").write_text(json.dumps({"cameras": {"wrist": view}}))
    (folder.parent / "state.json").write_text('{"last_capture_id": "obs/call_052"}')
    (folder.parent / "call_053").mkdir()
    (folder.parent / "call_053/cameras.json").write_text("{}")
    frame = sdk.load_capture("wrist", obs_dir=folder.parent)
    assert frame.capture_id == "call_052"
    colors_f, xyz_f, valid = frame.rgb_xyz()
    np.testing.assert_equal(valid, [[False, False, False, True], [False, True, False, False]])
    dense = sdk.unproject_capture("call_052", "wrist", obs_dir=folder.parent, as_grid=True, include_rgb=True)
    np.testing.assert_equal(dense["valid"], valid)
    np.testing.assert_allclose(dense["world_pos_m"], xyz_f, equal_nan=True)
    np.testing.assert_equal(dense["rgb"], colors_f)
    sparse = sdk.unproject_capture(
        "call_052", "wrist", [[3, 0], [1, 1], [2, 1]], normalized=False, obs_dir=folder.parent
    )
    np.testing.assert_equal(sparse["valid"], [True, True, False])
    np.testing.assert_allclose(sparse["world_pos_m"], xyz_f[[0, 1, 1], [3, 1, 2]], equal_nan=True)
    pts, uv = frame.points(mask=~valid, return_uv=True)
    assert pts.shape == (0, 3) and uv.shape == (0, 2) and uv.dtype == np.int64
    frame.depth[:] = np.nan
    colors, xyz, valid = frame.rgb_xyz()
    np.testing.assert_equal(colors, rgb)
    assert np.isnan(xyz).all() and not valid.any()


@pytest.mark.parametrize("cid", ["../call_052", "obs/..", "obs/obs/call_052", "/obs/call_052"])
def test_capture_rejects_unrelated_paths(cid):
    for read in (sdk.Frame.open, sdk.unproject_capture):
        with pytest.raises(ValueError, match="capture_id"):
            read(cid, "wrist")
    with pytest.raises(ValueError, match="capture_id"):
        sdk.load_all(cid)


def test_quat_product_and_tool_axes():
    q = sdk.quat_mul_wxyz([2, 0, 0, 2], [1, 1, 0, 0])
    expected = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(cm.quat_wxyz_to_rot(q), expected, atol=1e-14)
    np.testing.assert_allclose(cm.quat_mul_wxyz(q, q * [1, -1, -1, -1]), [1, 0, 0, 0], atol=1e-14)
    for hint in ({"tool_x": [-4, 2, 0]}, {"tool_y": [3, 0, 2]}):
        rot = cm.quat_wxyz_to_rot(sdk.quat_from_axes(tool_z=[5, 0, 0], **hint))
        np.testing.assert_allclose(rot, expected, atol=1e-14)
        assert np.linalg.det(rot) == pytest.approx(1)
    with pytest.raises(ValueError):
        cm.quat_mul_wxyz(q, [0] * 4)
    with pytest.raises(ValueError):
        cm.quat_mul_wxyz([np.nan, 1, 2, 3], [1, 0, 0, 0])
    with pytest.raises(ValueError):
        cm.quat_mul_wxyz([np.inf, 0, 0, 0], [1, 0, 0, 0])


@pytest.mark.parametrize(
    "hint",
    [
        {},
        {"tool_x": [1, 0, 0], "tool_y": [0, 1, 0]},
        {"tool_x": [0, 0, -2]},
        {"tool_y": [0, 0, 0]},
        {"tool_y": [0, np.nan, 1]},
    ],
)
def test_axes_need_one_independent_hint(hint):
    with pytest.raises(ValueError):
        cm.quat_from_axes(tool_z=[0, 0, 1], **hint)


@pytest.mark.parametrize("start,turn", [(170, 35), (-170, -35), (5, 130), (-45, -120), (35, 0)])
def test_signed_rotation_with_axial_components(start, turn):
    def normal(degrees):
        angle = np.deg2rad(degrees)
        return np.array([np.cos(angle), np.sin(angle), 4])

    u, v = normal(start), normal(start + turn)
    angle = np.deg2rad(turn)
    assert sdk.signed_plane_rotation_rad(u, v, [0, 0, 7]) == pytest.approx(angle)
    assert cm.signed_plane_rotation_rad(u, v, [0, 0, -3]) == pytest.approx(-angle)
    ref = normal(start + turn / 2)
    for a, b in ((-u, v), (u, -v), (-u, -v)):
        assert cm.signed_plane_rotation_rad(a, b, [0, 0, 2], reference=ref) == pytest.approx(angle)


def test_signed_rotation_rejects_undefined_directions():
    x, y, z = np.eye(3)
    for axis in (x, -y, np.zeros(3)):
        with pytest.raises(ValueError):
            cm.signed_plane_rotation_rad(x, y, axis)
    with pytest.raises(ValueError):
        cm.signed_plane_rotation_rad(x, y, z, reference=x)


def test_signed_rotation_atlas_and_oblique_axis():
    theta = cm.signed_plane_rotation_rad([0.148, 0.989, 0], [-0.250, 0.968, 0], [0, 0, 1])
    assert theta == pytest.approx(0.4013, abs=1e-4)
    axis = np.array([1, 2, 3])
    u = np.array([2, -1, 0])
    assert cm.signed_plane_rotation_rad(u + axis, np.cross(axis, u) - axis, axis) == pytest.approx(np.pi / 2)


def test_self_occlusion_preserves_pixels_and_jaw_gap():
    geometry = panda_gripper_spec(None, [0, 0, 0.097, 1, 0, 0, 0])["gripper_geometry"]
    bounds = sdk.gripper_world_bounds([1, 2, 3], [1, 0, 0, 1], 0.08, geometry)
    p0, p1 = bounds["pad_centers_world_m"]
    xyz = np.array(
        [[p0, p1, np.mean([p0, p1], axis=0)], [bounds["palm_box_aabb_world_m"]["min"], [0, 0, 0], [np.nan] * 3]]
    )
    before = xyz.copy()
    xyz.setflags(write=False)
    mask = sdk.self_occlusion_mask(xyz, bounds)
    assert mask.dtype == bool
    np.testing.assert_equal(mask, [[True, True, False], [True, False, False]])
    np.testing.assert_equal(cm.self_occlusion_mask(xyz.reshape(-1, 3), bounds), mask.ravel())
    np.testing.assert_equal(xyz, before)
    with pytest.raises(ValueError):
        cm.self_occlusion_mask(xyz[..., :1], bounds)


def test_joint_pd_positional_order_and_clip():
    args = ([1, 0], [1, -2], [2, -1])
    kp, kd, bias = [20, 40], [3, 4], [1, 2]
    np.testing.assert_allclose(cm.joint_pd_torque(*args, kp, kd, bias), [5, -4])
    np.testing.assert_equal(
        cm.joint_pd_torque(*args, kp, kd, bias, None),
        cm.joint_pd_torque(*args, kp_joint=kp, kd_joint=kd, qfrc_bias=bias, q_err_clip=None),
    )


@pytest.mark.parametrize(
    "code,expected",
    [
        ("# test\nif :", "load failed: <custom_controller> line 2: SyntaxError: invalid syntax"),
        ("x = 1\n1 / 0", "load failed: <custom_controller> line 2: ZeroDivisionError: division by zero"),
        (
            "def inner():\n    return 1 / 0\ndef compute_action(obs, goal):\n    inner()",
            "runtime error: <custom_controller> line 2: ZeroDivisionError: division by zero",
        ),
        (
            "def compute_action(obs, goal):\n    import json\n    json.loads('!')",
            "runtime error: <custom_controller> line 3: json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
        ),
        (
            "def compute_action(obs, goal):\n    e = RuntimeError('bad gain')\n    if hasattr(e, 'add_note'): e.add_note('worker internal note')\n    raise e",
            "runtime error: <custom_controller> line 4: RuntimeError: bad gain",
        ),
        (
            "def compute_action(obs, goal):\n    return {'torque': [1]}",
            "runtime error: ValueError: torque must have 7 numbers, got 1",
        ),
    ],
)
def test_worker_reports_only_user_line_and_exception_tail(code, expected):
    requests = [{"code": code}, {"obs": {}}]
    result = subprocess.run(
        [sys.executable, worker.__file__],
        check=True,
        capture_output=True,
        text=True,
        input="".join(json.dumps(req) + "\n" for req in requests),
    )
    assert json.loads(result.stdout.splitlines()[-1]) == {"ok": False, "kind": "model", "error": expected}


def test_staged_named_exports_at_desk_and_below(tmp_path):
    desk = tmp_path / "desk"
    sub = desk / "scripts"
    sub.mkdir(parents=True)
    (desk / "robot_sdk").symlink_to(stage_robot_sdk(stage_parent=tmp_path / "stage"))
    probe = """
import sys
import robot_sdk as sdk
import control_math as cm
assert sdk.fit_circle_2d is sdk.vision.fit_circle_2d
for name in ('quat_mul_wxyz', 'quat_from_axes', 'self_occlusion_mask', 'signed_plane_rotation_rad'):
    assert getattr(sdk, name) is getattr(sdk.control_math, name)
    assert callable(getattr(cm, name))
assert 'PIL' not in sys.modules
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(robot_sdk_pythonpath_entries(desk / "robot_sdk")))
    for cwd in (desk, sub):
        subprocess.run([sys.executable, "-c", probe], cwd=cwd, env=env, check=True)


def test_fit_circle_2d_returns_signed_radial_errors():
    points = np.array([[3, 2], [1, 4.1], [-1, 2], [1, -0.1]])
    center, radius, errors = sdk.fit_circle_2d(points)
    np.testing.assert_allclose(center, [1, 2])
    assert 2 < radius < 2.1
    np.testing.assert_allclose(errors, np.linalg.norm(points - center, axis=1) - radius)
    with pytest.raises(ValueError, match="non-collinear"):
        sdk.fit_circle_2d([[0, 0], [1, 1], [2, 2]])
