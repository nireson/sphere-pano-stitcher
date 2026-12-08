"""Bundle adjustment on synthetic correspondences with known ground truth."""

from __future__ import annotations

import math

import numpy as np
import pytest

from spherepano.bundle import BundleProblem, levenberg_marquardt
from spherepano.features import Matches
from spherepano.geometry import angle_between, cam_to_pixel, pixel_to_cam, rot_from_ypr, so3_exp, so3_log

W, H, F = 640, 480, 480.0
GROUND = 0.75  # ground plane distance below the rig centre (the model's nominal value)


def rig(seed: int = 0, tilt_noise_deg: float = 1.0, yaw_noise_deg: float = 3.0):
    """True rotations of a small sphere pattern and noisy gimbal priors for them."""
    rng = np.random.default_rng(seed)
    nominal = [(yaw, pitch) for pitch, count in ((0, 6), (-45, 6)) for yaw in np.arange(count) * 360 / count]
    nominal.append((0, -90))
    R_true, R_prior = [], []
    for yaw, pitch in nominal:
        R = rot_from_ypr(yaw, pitch, 0)
        R_true.append(R)
        noise = np.radians(rng.normal(0, [tilt_noise_deg, tilt_noise_deg, yaw_noise_deg]))
        R_prior.append(so3_exp(np.array([0, 0, noise[2]])) @ R @ so3_exp(np.array([noise[0], noise[1], 0])))
    return R_true, R_prior


def make_matches(R_true, centers=None, n_per_pair: int = 60, noise_px: float = 0.3, seed: int = 0) -> Matches:
    """Project random scene points into every overlapping pair. With ``centers`` the points below the
    horizon lie on a ground plane, so camera drift shows up as parallax."""
    rng = np.random.default_rng(seed)
    n = len(R_true)
    C = np.zeros((n, 3)) if centers is None else centers
    parts = []
    for a in range(n):
        for b in range(a + 1, n):
            u = rng.uniform(0, W, 4 * n_per_pair)
            v = rng.uniform(0, H, 4 * n_per_pair)
            q = pixel_to_cam(u, v, F, W / 2, H / 2) @ R_true[a].T
            Y = q.copy()
            down = q[:, 2] < -1e-3
            if centers is not None and down.any():
                t = (-GROUND - C[a, 2]) / q[down, 2]
                Y[down] = C[a] + q[down] * t[:, None] - C[b]
            ub, vb, ok = cam_to_pixel(Y @ R_true[b], F, W / 2, H / 2)
            ok &= (ub > 0) & (ub < W) & (vb > 0) & (vb < H)
            idx = np.nonzero(ok)[0][:n_per_pair]
            if len(idx) < min(15, n_per_pair):
                continue
            pa = np.stack([u[idx], v[idx]], 1) + rng.normal(0, noise_px, (len(idx), 2))
            pb = np.stack([ub[idx], vb[idx]], 1) + rng.normal(0, noise_px, (len(idx), 2))
            parts.append((a, b, pa, pb))
    return Matches.concat(parts)


def gauge_free_errors(R_solved, R_true) -> np.ndarray:
    """Per-camera angular error (deg) after removing the best global rotation."""
    G = so3_exp(np.mean([so3_log(Rs @ Rt.T) for Rs, Rt in zip(R_solved, R_true, strict=True)], axis=0))
    return np.degrees([angle_between(G @ Rt, Rs) for Rs, Rt in zip(R_solved, R_true, strict=True)])


def test_rotation_only_converges_from_noisy_gimbal_angles() -> None:
    R_true, R_prior = rig()
    m = make_matches(R_true)
    prob = BundleProblem(m, len(R_true), R_prior, F * 1.03, W, H, robust_px=2.0)  # focal 3 % off too
    x0 = prob.x0()
    before = gauge_free_errors(prob.unpack(x0)[0], R_true)
    x, report = levenberg_marquardt(prob, x0)
    R, f, k1, k2, _, _ = prob.unpack(x)
    after = gauge_free_errors(R, R_true)

    assert report.converged
    assert report.final_cost < 0.05 * report.initial_cost
    assert np.median(before) > 1.0
    assert after.max() < 0.05
    assert f == pytest.approx(F, rel=2e-3)
    assert abs(k1) < 0.01 and abs(k2) < 0.01
    assert np.median(prob.match_errors(x)) < 0.6  # about the injected pixel noise


def test_robust_loss_ignores_gross_outliers() -> None:
    R_true, R_prior = rig(seed=4)
    m = make_matches(R_true, seed=4)
    rng = np.random.default_rng(5)
    bad = rng.random(m.count) < 0.1  # 10 % of matches point somewhere random
    m.pb[bad] = rng.uniform(0, [W, H], (int(bad.sum()), 2))
    prob = BundleProblem(m, len(R_true), R_prior, F, W, H, robust_px=2.0)
    x, _ = levenberg_marquardt(prob, prob.x0())
    assert gauge_free_errors(prob.unpack(x)[0], R_true).max() < 0.1


@pytest.mark.parametrize("parallax", [False, True])
def test_analytic_jacobian_matches_finite_differences(parallax: bool) -> None:
    R_true, R_prior = rig(seed=1)
    centers = np.random.default_rng(1).normal(0, 0.01, (len(R_true), 3))
    m = make_matches(R_true, centers=centers, n_per_pair=8, seed=1)
    prob = BundleProblem(m, len(R_true), R_prior, F, W, H, use_parallax=parallax)
    rng = np.random.default_rng(2)
    x = prob.x0() + rng.normal(0, 0.01, prob.npar)
    x[prob.nr + 1 : prob.nr + 3] = [-0.03, 0.01]  # non-zero distortion
    J = prob.dense_jacobian(x)
    eps = 1e-6
    for col in range(prob.npar):
        dx = np.zeros(prob.npar)
        dx[col] = eps
        num = (prob.evaluate(x + dx, jac=False)[0] - prob.evaluate(x - dx, jac=False)[0]).ravel() / (2 * eps)
        scale = max(1.0, np.abs(num).max())
        assert np.abs(num - J[:, col]).max() / scale < 1e-4, f"column {col}"


def test_parallax_model_recovers_camera_drift() -> None:
    R_true, R_prior = rig(seed=2, tilt_noise_deg=0.5, yaw_noise_deg=1.5)
    n = len(R_true)
    # a drone 50 m up drifting about 0.4 m between shots: 0.008 in units of the height
    centers = np.random.default_rng(3).normal(0, 0.008, (n, 3))
    centers -= centers.mean(0)
    m = make_matches(R_true, centers=centers, n_per_pair=80, noise_px=0.2, seed=2)

    rot = BundleProblem(m, n, R_prior, F, W, H, use_parallax=False, robust_px=2.0)
    x_rot, _ = levenberg_marquardt(rot, rot.x0())
    par = BundleProblem(m, n, R_prior, F, W, H, use_parallax=True, robust_px=2.0)
    x_par = par.x0()
    x_par[: par.nr + 4] = x_rot[: rot.nr + 4]
    x_par, report = levenberg_marquardt(par, x_par, max_iter=80)

    e_rot = np.median(rot.match_errors(x_rot))
    e_par = np.median(par.match_errors(x_par))
    assert report.converged
    assert e_par < 0.5 * e_rot
    C = par.unpack(x_par)[4]
    # drift is recovered to within a fraction of its size (it is weakly observable vertically)
    assert np.abs(C[:, :2] - centers[:, :2]).mean() < 0.5 * np.abs(centers[:, :2]).mean()
    assert math.isfinite(par.cost(x_par))
