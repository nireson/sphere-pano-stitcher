"""Mapping between photo pixels and panorama directions for a solved :class:`Alignment`."""

from __future__ import annotations

import math

import numpy as np

from .align import Alignment
from .geometry import FloatArray, cam_to_pixel, pixel_to_cam

Box = tuple[int, int, int, int, bool]  # x0, y0, w, h, wraps-the-full-width


def pixels_to_dirs(al: Alignment, k: int, u: FloatArray, v: FloatArray) -> FloatArray:
    """Photo pixels (full-res coordinates) -> unit directions seen from the panorama centre."""
    d = pixel_to_cam(u, v, al.f, al.cx, al.cy, al.k1, al.k2)
    q = d @ al.rotations[k].T
    L = np.asarray(al.level)
    if not al.use_parallax:
        return q @ L.T
    c = al.centers[k]
    down = q[..., 2] < -1e-4
    t = np.where(down, (-al.plane_dist - c[2]) / np.where(down, q[..., 2], -1.0), 0.0)
    P = c + q * t[..., None]
    n = np.linalg.norm(P, axis=-1, keepdims=True)
    P = P / np.where(n > 0, n, 1.0)
    return np.where(down[..., None], P, q) @ L.T


def dirs_to_pixels(
    al: Alignment, k: int, dirs: FloatArray, scale: float = 1.0
) -> tuple[FloatArray, FloatArray, np.ndarray]:
    """Unit directions from the panorama centre -> (u, v, valid) pixel coordinates in photo k.

    ``scale`` rescales the returned coordinates for a resized copy of the photo, keeping pixel
    centres consistent: ``u_s = (u + 0.5) * scale - 0.5``.
    """
    dirs = dirs @ np.asarray(al.level)  # gravity-level direction -> model world
    if al.use_parallax:
        c = al.centers[k]
        down = dirs[..., 2] < -1e-4
        t = np.where(down, al.plane_dist / np.where(down, -dirs[..., 2], 1.0), 0.0)
        q = np.where(down[..., None], dirs * t[..., None] - c, dirs)
    else:
        q = dirs
    d = q @ al.rotations[k]  # world -> camera (R^T q for row vectors)
    u, v, ok = cam_to_pixel(d, al.f, al.cx, al.cy, al.k1, al.k2)
    ok &= (u > -0.5) & (u < al.width - 0.5) & (v > -0.5) & (v < al.height - 0.5)
    if scale != 1.0:
        u = (u + 0.5) * scale - 0.5
        v = (v + 0.5) * scale - 0.5
    return u, v, ok


def lonlat_grid(W: int, H: int, x0: int, y0: int, w: int, h: int, step: int = 1, center_lon: float = 0.0) -> FloatArray:
    """Directions of the pixel centres of sub-block (x0, y0, w, h) of a W x H equirect.

    With ``step > 1`` a coarse grid is returned that includes the far edge, for
    :func:`upsample_grid`.
    """
    extra = step if step > 1 else 0
    xs = x0 + np.arange(0, w + extra, step, dtype=np.float64)
    ys = y0 + np.arange(0, h + extra, step, dtype=np.float64)
    lon = (xs + 0.5) / W * 2 * math.pi - math.pi + center_lon
    lat = math.pi / 2 - (ys + 0.5) / H * math.pi
    LON, LAT = np.meshgrid(lon, lat)
    cl = np.cos(LAT)
    return np.stack([np.sin(LON) * cl, np.cos(LON) * cl, np.sin(LAT)], axis=-1)


def upsample_grid(G: FloatArray, step: int, h: int, w: int) -> FloatArray:
    """Corner-aligned bilinear upsampling of a coarse grid sampled every ``step`` pixels."""
    if step == 1:
        return G[:h, :w]
    t = np.arange(step) / step
    a, b = G[:-1], G[1:]
    rows = (a[:, None] * (1 - t)[None, :, None] + b[:, None] * t[None, :, None]).reshape(-1, G.shape[1])
    rows = np.concatenate([rows, G[-1:]], 0)
    a, b = rows[:, :-1], rows[:, 1:]
    out = (a[:, :, None] * (1 - t)[None, None, :] + b[:, :, None] * t[None, None, :]).reshape(rows.shape[0], -1)
    out = np.concatenate([out, rows[:, -1:]], 1)
    return out[:h, :w]


def footprint(al: Alignment, k: int, W: int, H: int, center_lon: float = 0.0, margin: int = 0) -> Box:
    """Bounding box of photo k in a W x H equirect. ``x0`` may be negative or the box may run past
    ``W`` (callers wrap); a photo that contains a pole spans the full width."""
    n = 24
    us = np.concatenate(
        [np.linspace(0, al.width - 1, n), np.full(n, al.width - 1.0), np.linspace(al.width - 1, 0, n), np.zeros(n)]
    )
    vs = np.concatenate(
        [np.zeros(n), np.linspace(0, al.height - 1, n), np.full(n, al.height - 1.0), np.linspace(al.height - 1, 0, n)]
    )
    gu, gv = np.meshgrid(np.linspace(0, al.width - 1, 9), np.linspace(0, al.height - 1, 7))
    us = np.concatenate([us, gu.ravel()])
    vs = np.concatenate([vs, gv.ravel()])
    d = pixels_to_dirs(al, k, us, vs)
    lon = np.arctan2(d[:, 0], d[:, 1]) - center_lon
    lat = np.arcsin(np.clip(d[:, 2], -1, 1))
    ctr = pixels_to_dirs(al, k, np.array([al.width / 2]), np.array([al.height / 2]))[0]
    clon = math.atan2(ctr[0], ctr[1]) - center_lon
    rel = (lon - clon + math.pi) % (2 * math.pi) - math.pi
    full = False
    for z in (1.0, -1.0):
        _, _, ok = dirs_to_pixels(al, k, np.array([[0.0, 0.0, z]]))
        if ok[0]:
            full = True
            lat = np.append(lat, z * math.pi / 2)
    if not full and (rel.max() - rel.min()) > 1.6 * math.pi:
        full = True
    y0 = max(0, math.floor((math.pi / 2 - lat.max()) / math.pi * H) - 2 - margin)
    y1 = min(H, math.ceil((math.pi / 2 - lat.min()) / math.pi * H) + 2 + margin)
    if full:
        return 0, y0, W, y1 - y0, True
    x0 = math.floor((clon + rel.min() + math.pi) / (2 * math.pi) * W) - 2 - margin
    x1 = math.ceil((clon + rel.max() + math.pi) / (2 * math.pi) * W) + 2 + margin
    if x1 - x0 >= W:
        return 0, y0, W, y1 - y0, True
    return x0, y0, x1 - x0, y1 - y0, False


def photo_boxes(al: Alignment, W: int, H: int, center_lon: float, margin: int = 2, align_to: int = 1) -> list[Box]:
    """Footprints of every photo, optionally snapped outward to multiples of ``align_to``."""
    boxes = []
    for k in range(len(al.rotations)):
        x0, y0, w, h, full = footprint(al, k, W, H, center_lon, margin=margin)
        if not full:
            x1 = -((-(x0 + w)) // align_to) * align_to
            x0 = (x0 // align_to) * align_to
            w = x1 - x0
            if w >= W:
                x0, w, full = 0, W, True
        y1 = min(H, -((-(y0 + h)) // align_to) * align_to)
        y0 = (y0 // align_to) * align_to
        boxes.append((x0, y0, w, y1 - y0, full))
    return boxes
