"""Rotations, the camera model and equirectangular coordinates.

Conventions
-----------
World:  x = east, y = north, z = up.
Camera: x = right, y = down, z = forward (OpenCV).

A camera rotation ``R`` (3x3) maps camera vectors to world vectors: its columns are the camera's
right / down / forward axes expressed in world coordinates. World -> camera is ``R.T``.

Lens model: pixels ``(u, v)`` are normalised, ``xd = (u - cx) / f``, ``yd = (v - cy) / f``, then
undistorted with ``xu = xd * (1 + k1 r^2 + k2 r^4)`` where ``r^2 = xd^2 + yd^2``.

Equirectangular: longitude is measured clockwise from north (``atan2(east, north)``), latitude
from the horizon, positive up.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEG = math.pi / 180.0

FloatArray = NDArray[np.float64]


def rot_from_ypr(yaw: float, pitch: float, roll: float) -> FloatArray:
    """Gimbal yaw/pitch/roll in degrees (world referenced, as drones report them) -> camera-to-world."""
    y, p, r = yaw * DEG, pitch * DEG, roll * DEG
    fwd = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])
    right0 = np.array([math.cos(y), -math.sin(y), 0.0])
    down0 = np.cross(fwd, right0)
    cr, sr = math.cos(r), math.sin(r)
    right = right0 * cr + down0 * sr
    down = down0 * cr - right0 * sr
    return np.stack([right, down, fwd], axis=1)


def ypr_from_rot(R: FloatArray) -> tuple[float, float, float]:
    """Inverse of :func:`rot_from_ypr` (degrees). Yaw is undefined straight up/down."""
    fwd = R[:, 2]
    pitch = math.asin(max(-1.0, min(1.0, float(fwd[2]))))
    yaw = math.atan2(fwd[0], fwd[1])
    right0 = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    down0 = np.cross(fwd, right0)
    roll = math.atan2(float(R[:, 0] @ down0), float(R[:, 0] @ right0))
    return yaw / DEG, pitch / DEG, roll / DEG


def skew(v: FloatArray) -> FloatArray:
    """Cross-product matrices: (..., 3) -> (..., 3, 3) with ``skew(a) @ b == cross(a, b)``."""
    v = np.asarray(v, dtype=np.float64)
    S = np.zeros((*v.shape[:-1], 3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def so3_exp(w: ArrayLike) -> FloatArray:
    """Rodrigues' formula, vectorised: axis-angle (..., 3) -> rotation (..., 3, 3)."""
    w = np.asarray(w, dtype=np.float64)
    th = np.linalg.norm(w, axis=-1, keepdims=True)
    small = th < 1e-12
    k = np.where(small, 0.0, w / np.where(small, 1.0, th))
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    th = th[..., 0]
    c, s = np.cos(th), np.sin(th)
    C = 1 - c
    R = np.empty((*w.shape[:-1], 3, 3))
    R[..., 0, 0] = c + kx * kx * C
    R[..., 0, 1] = kx * ky * C - kz * s
    R[..., 0, 2] = kx * kz * C + ky * s
    R[..., 1, 0] = ky * kx * C + kz * s
    R[..., 1, 1] = c + ky * ky * C
    R[..., 1, 2] = ky * kz * C - kx * s
    R[..., 2, 0] = kz * kx * C - ky * s
    R[..., 2, 1] = kz * ky * C + kx * s
    R[..., 2, 2] = c + kz * kz * C
    return R


def so3_log(R: FloatArray) -> FloatArray:
    """Rotation matrix -> axis-angle vector (inverse of :func:`so3_exp`)."""
    tr = float(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    th = math.acos(tr)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    if th < 1e-9:
        return v
    s = math.sin(th)
    if s < 1e-6:  # rotation by ~pi: take the axis from the symmetric part
        evals, evecs = np.linalg.eigh((R + R.T) / 2)
        return evecs[:, int(np.argmax(evals))] * th
    return v * (th / s)


def so3_left_jacobian(w: FloatArray) -> FloatArray:
    """Left Jacobian of SO(3) for a batch of axis-angle vectors (n, 3) -> (n, 3, 3)."""
    th = np.linalg.norm(w, axis=1)[:, None, None]
    K = skew(w)
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    a = np.where(small, 0.5, (1 - np.cos(ths)) / ths**2)
    b = np.where(small, 1 / 6, (ths - np.sin(ths)) / ths**3)
    return np.eye(3)[None] + a * K + b * (K @ K)


def angle_between(Ra: FloatArray, Rb: FloatArray) -> float:
    """Geodesic distance between two rotations, in radians."""
    return float(np.linalg.norm(so3_log(Ra.T @ Rb)))


# ------------------------------------------------------------------------------------------
# Lens


def undistort_norm(xd: FloatArray, yd: FloatArray, k1: float, k2: float) -> tuple[FloatArray, FloatArray]:
    r2 = xd * xd + yd * yd
    s = 1 + k1 * r2 + k2 * r2 * r2
    return xd * s, yd * s


def distort_norm(xu: FloatArray, yu: FloatArray, k1: float, k2: float, iters: int = 6) -> tuple[FloatArray, FloatArray]:
    """Inverse of :func:`undistort_norm` (Newton iterations on the radius)."""
    if k1 == 0 and k2 == 0:
        return xu, yu
    ru = np.sqrt(xu * xu + yu * yu)
    rd = ru.copy()
    for _ in range(iters):
        r2 = rd * rd
        f = rd * (1 + k1 * r2 + k2 * r2 * r2) - ru
        df = 1 + 3 * k1 * r2 + 5 * k2 * r2 * r2
        rd = rd - f / np.where(np.abs(df) < 1e-6, 1e-6, df)
    nz = ru > 1e-12
    scale = np.where(nz, rd / np.where(nz, ru, 1.0), 1.0)
    return xu * scale, yu * scale


def distortion_ok(
    xu: FloatArray, yu: FloatArray, xd: FloatArray, yd: FloatArray, k1: float, k2: float
) -> NDArray[np.bool_]:
    """True where ``(xd, yd)`` really is the distorted image of ``(xu, yu)``.

    With barrel distortion (k1 < 0) the radial polynomial turns over at some radius: rays further
    off-axis than that have no image at all, and Newton's method then returns an arbitrary point,
    sometimes inside the frame. Such a ray would paint content from a different direction into the
    panorama (found on a real derived set: a ridge and sky pasted ~75 deg off-axis). Keep only
    solutions on the rising branch of the polynomial that reproduce the undistorted point."""
    if k1 == 0 and k2 == 0:
        return np.ones(np.shape(xu), bool)
    r2 = xd * xd + yd * yd
    rising = 1 + 3 * k1 * r2 + 5 * k2 * r2 * r2 > 0
    bx, by = undistort_norm(xd, yd, k1, k2)
    ru = np.sqrt(xu * xu + yu * yu)
    close = np.hypot(bx - xu, by - yu) <= 1e-6 * (1 + ru)
    return rising & close


def pixel_to_cam(
    u: ArrayLike, v: ArrayLike, f: float, cx: float, cy: float, k1: float = 0.0, k2: float = 0.0
) -> FloatArray:
    """Pixel coordinates -> unit ray directions in the camera frame (..., 3)."""
    xd = (np.asarray(u, np.float64) - cx) / f
    yd = (np.asarray(v, np.float64) - cy) / f
    xu, yu = undistort_norm(xd, yd, k1, k2)
    d = np.stack([xu, yu, np.ones_like(xu)], axis=-1)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def cam_to_pixel(
    d: FloatArray, f: float, cx: float, cy: float, k1: float = 0.0, k2: float = 0.0
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """Camera-frame directions (..., 3) -> (u, v, valid). ``valid`` is False behind the camera."""
    z = d[..., 2]
    valid = z > 1e-6
    zs = np.where(valid, z, 1.0)
    xu, yu = d[..., 0] / zs, d[..., 1] / zs
    xd, yd = distort_norm(xu, yu, k1, k2)
    valid &= distortion_ok(xu, yu, xd, yd, k1, k2)
    return xd * f + cx, yd * f + cy, valid


# ------------------------------------------------------------------------------------------
# Sphere


def lonlat_to_dir(lon: ArrayLike, lat: ArrayLike) -> FloatArray:
    lon = np.asarray(lon, np.float64)
    lat = np.asarray(lat, np.float64)
    cl = np.cos(lat)
    return np.stack([np.sin(lon) * cl, np.cos(lon) * cl, np.sin(lat)], axis=-1)


def dir_to_lonlat(d: FloatArray) -> tuple[FloatArray, FloatArray]:
    lon = np.arctan2(d[..., 0], d[..., 1])
    lat = np.arcsin(np.clip(d[..., 2], -1, 1))
    return lon, lat


def equirect_pixel_to_lonlat(
    x: ArrayLike, y: ArrayLike, W: int, H: int, center_lon: float = 0.0
) -> tuple[FloatArray, FloatArray]:
    """Equirect pixel coordinates (pixel centres at integer + 0.5 edges) -> (lon, lat) radians."""
    lon = (np.asarray(x, np.float64) + 0.5) / W * 2 * math.pi - math.pi + center_lon
    lat = math.pi / 2 - (np.asarray(y, np.float64) + 0.5) / H * math.pi
    return lon, lat


def lonlat_to_equirect_pixel(
    lon: ArrayLike, lat: ArrayLike, W: int, H: int, center_lon: float = 0.0
) -> tuple[FloatArray, FloatArray]:
    """Inverse of :func:`equirect_pixel_to_lonlat` (x wrapped into [-0.5, W - 0.5))."""
    rel = (np.asarray(lon, np.float64) - center_lon + math.pi) % (2 * math.pi)
    x = rel / (2 * math.pi) * W - 0.5
    y = (math.pi / 2 - np.asarray(lat, np.float64)) / math.pi * H - 0.5
    return x, y
