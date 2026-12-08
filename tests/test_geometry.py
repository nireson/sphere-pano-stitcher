import math

import numpy as np
import pytest

from spherepano import geometry as g


@pytest.mark.parametrize(("yaw", "pitch", "roll"), [(0, 0, 0), (37.5, -20, 0), (-150, 45, 3), (90, -60, -7)])
def test_ypr_round_trip(yaw: float, pitch: float, roll: float) -> None:
    R = g.rot_from_ypr(yaw, pitch, roll)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(g.ypr_from_rot(R), (yaw, pitch, roll), atol=1e-9)


def test_ypr_axes_follow_the_world_convention() -> None:
    # yaw 0 looks north, yaw 90 looks east, pitch -90 looks straight down
    assert np.allclose(g.rot_from_ypr(0, 0, 0)[:, 2], [0, 1, 0])
    assert np.allclose(g.rot_from_ypr(90, 0, 0)[:, 2], [1, 0, 0])
    assert np.allclose(g.rot_from_ypr(0, -90, 0)[:, 2], [0, 0, -1], atol=1e-12)
    # the camera's "down" axis points down when level
    assert np.allclose(g.rot_from_ypr(30, 0, 0)[:, 1], [0, 0, -1])


def test_so3_exp_log_round_trip() -> None:
    rng = np.random.default_rng(0)
    for w in [*rng.normal(size=(20, 3)), np.zeros(3), np.array([0, 0, math.pi - 1e-7])]:
        w = w if np.linalg.norm(w) < math.pi else w / np.linalg.norm(w) * 3.0
        assert np.allclose(g.so3_log(g.so3_exp(w)), w, atol=1e-6)


def test_so3_exp_is_batched_rodrigues() -> None:
    w = np.array([[0, 0, math.pi / 2], [math.pi / 2, 0, 0]])
    R = g.so3_exp(w)
    assert np.allclose(R[0] @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(R[1] @ [0, 1, 0], [0, 0, 1])


def test_left_jacobian_matches_finite_differences() -> None:
    # d/dw_i exp(w) = skew(J_l(w) e_i) exp(w)
    rng = np.random.default_rng(1)
    w = rng.normal(size=3) * 0.7
    Jl = g.so3_left_jacobian(w[None])[0]
    R = g.so3_exp(w)
    eps = 1e-6
    for i in range(3):
        dw = np.zeros(3)
        dw[i] = eps
        dR = (g.so3_exp(w + dw) - g.so3_exp(w - dw)) / (2 * eps)
        S = dR @ R.T
        assert np.allclose([S[2, 1], S[0, 2], S[1, 0]], Jl[:, i], atol=1e-7)


def test_angle_between() -> None:
    Ra = g.rot_from_ypr(10, 0, 0)
    Rb = g.rot_from_ypr(25, 0, 0)
    assert math.degrees(g.angle_between(Ra, Rb)) == pytest.approx(15.0)


def test_distortion_inverse() -> None:
    rng = np.random.default_rng(2)
    x, y = rng.uniform(-0.6, 0.6, (2, 200))
    xu, yu = g.undistort_norm(x, y, -0.08, 0.02)
    xd, yd = g.distort_norm(xu, yu, -0.08, 0.02)
    assert np.allclose(xd, x, atol=1e-9)
    assert np.allclose(yd, y, atol=1e-9)


def test_pixel_camera_round_trip() -> None:
    rng = np.random.default_rng(3)
    u, v = rng.uniform(0, 4000, 100), rng.uniform(0, 3000, 100)
    d = g.pixel_to_cam(u, v, 2900.0, 2000, 1500, k1=-0.02, k2=0.01)
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0)
    u2, v2, ok = g.cam_to_pixel(d, 2900.0, 2000, 1500, k1=-0.02, k2=0.01)
    assert ok.all()
    assert np.allclose(u2, u, atol=1e-6)
    assert np.allclose(v2, v, atol=1e-6)


def test_cam_to_pixel_rejects_rays_behind_the_camera() -> None:
    _, _, ok = g.cam_to_pixel(np.array([[0.0, 0.0, -1.0], [0.1, 0.0, 1.0]]), 100, 50, 50)
    assert ok.tolist() == [False, True]


def test_equirect_pixel_round_trip() -> None:
    W, H = 2048, 1024
    x, y = np.meshgrid(np.arange(0, W, 37.0), np.arange(0, H, 29.0))
    lon, lat = g.equirect_pixel_to_lonlat(x, y, W, H, center_lon=0.4)
    x2, y2 = g.lonlat_to_equirect_pixel(lon, lat, W, H, center_lon=0.4)
    assert np.allclose(x2, x)
    assert np.allclose(y2, y)
    d = g.lonlat_to_dir(lon, lat)
    lon2, lat2 = g.dir_to_lonlat(d)
    assert np.allclose(np.cos(lon2 - lon), 1.0)
    assert np.allclose(lat2, lat)


def test_barrel_distortion_rejects_rays_past_the_fold():
    """With k1 < 0 the radial polynomial turns over; rays beyond it must not land in the frame.

    Found on a real derived set (Lac Grand Desert): rays ~75-80 deg off-axis came back from
    Newton's method as pixels inside the photo and pasted a ridge and sky into the ground."""
    f, cx, cy, k1 = 1000.0, 672.0, 504.0, -0.012
    ang = np.radians(np.arange(0.0, 89.5, 0.25))
    d = np.stack([np.sin(ang), np.zeros_like(ang), np.cos(ang)], axis=-1)
    _u, _v, ok = g.cam_to_pixel(d, f, cx, cy, k1, 0.0)
    fold_ru = 2 / 3 / math.sqrt(3 * abs(k1))  # undistorted radius where d(ru)/d(rd) = 0
    beyond = np.tan(ang) > fold_ru * 1.001
    assert beyond.any() and not ok[beyond].any()
    # and every ray inside the frame still round-trips
    rng = np.random.default_rng(0)
    uu, vv = rng.uniform(0, 1344, 2000), rng.uniform(0, 1008, 2000)
    u2, v2, ok2 = g.cam_to_pixel(g.pixel_to_cam(uu, vv, f, cx, cy, k1, 0.0), f, cx, cy, k1, 0.0)
    assert ok2.all()
    assert np.abs(u2 - uu).max() < 1e-6 and np.abs(v2 - vv).max() < 1e-6
