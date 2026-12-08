import math

import numpy as np

from spherepano.align import Alignment
from spherepano.geometry import rot_from_ypr
from spherepano.projection import dirs_to_pixels, footprint, pixels_to_dirs, upsample_grid


def alignment(parallax: bool) -> Alignment:
    rots = [rot_from_ypr(yaw, -30, 2) for yaw in (0, 120, 240)] + [rot_from_ypr(0, -90, 0)]
    centers = np.array([[0.01, -0.005, 0.002], [-0.01, 0.0, 0.0], [0.0, 0.008, -0.002], [0.0, -0.003, 0.0]])
    return Alignment(
        rots,
        centers,
        0.8,
        parallax,
        500.0,
        320,
        240,
        -0.02,
        0.005,
        640,
        480,
        level=rot_from_ypr(0, 0.3, 0.2) @ rot_from_ypr(0, 0, 0).T,
    )


def test_pixel_direction_round_trip() -> None:
    rng = np.random.default_rng(0)
    for parallax in (False, True):
        al = alignment(parallax)
        for k in range(4):
            u, v = rng.uniform(1, 639, 300), rng.uniform(1, 479, 300)
            d = pixels_to_dirs(al, k, u, v)
            assert np.allclose(np.linalg.norm(d, axis=-1), 1.0)
            u2, v2, ok = dirs_to_pixels(al, k, d)
            assert ok.all()
            assert np.allclose(u2, u, atol=1e-6) and np.allclose(v2, v, atol=1e-6)


def test_scale_keeps_pixel_centres_consistent() -> None:
    al = alignment(False)
    d = pixels_to_dirs(al, 0, np.array([319.5]), np.array([239.5]))
    u, v, _ = dirs_to_pixels(al, 0, d, scale=0.5)
    assert np.allclose([u[0], v[0]], [159.5, 119.5])


def test_footprint_of_a_nadir_shot_spans_the_full_width() -> None:
    al = alignment(False)
    x0, y0, w, h, full = footprint(al, 3, 1024, 512)
    assert full and x0 == 0 and w == 1024
    assert y0 + h == 512  # reaches the bottom row
    x0, _, w, _, full = footprint(al, 0, 1024, 512)
    assert not full and 0 < w < 1024 * 0.5


def test_upsample_grid_is_exact_for_linear_functions() -> None:
    step = 4
    ys, xs = np.mgrid[0 : 13 * step + 1 : step, 0 : 9 * step + 1 : step].astype(float)
    G = 2 * xs - 3 * ys + 1
    up = upsample_grid(G, step, 12 * step, 8 * step)
    yy, xx = np.mgrid[0 : 12 * step, 0 : 8 * step]
    assert np.allclose(up, 2 * xx - 3 * yy + 1)
    assert math.isclose(up[0, 0], 1.0)
