"""Multi-band (Laplacian pyramid) blending on a 360-degree periodic canvas (Burt & Adelson 1983).

Each photo contributes only where the seam labels chose it, but its Laplacian bands are blended
with progressively blurred versions of that mask, so fine detail switches sharply at the seam
while low frequencies (exposure, sky gradients) transition smoothly. Bands are built from log
radiance by default, so a residual brightness difference becomes a smooth change of gain rather
than an added offset (no grey veils, nothing pushed below black). Pyramids of photos that wrap
past +-180 degrees are built with periodic padding, so the left and right edges join.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import cv2
import numpy as np

from .align import Alignment, Log
from .photometric import Photometric
from .projection import photo_boxes
from .warp import scatter_add_wrap, warp_photo

LOG_EPS = 1e-3


def choose_levels(W: int) -> int:
    """Pyramid depth: coarsest band about 64 px wide, between 4 and 9 levels."""
    return int(max(4, min(9, round(math.log2(W / 64.0)))))


def push_pull_fill(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid pixels with a smooth extrapolation of valid ones, so pyramids don't see edges."""
    if valid.all():
        return img
    m = valid.astype(np.float32)
    levels = []
    cur, cm = img * m[..., None], m
    while True:
        levels.append((cur, cm))
        if min(cur.shape[:2]) <= 2 or cm.min() > 0:
            break
        cur, cm = cv2.pyrDown(cur), cv2.pyrDown(cm)
    cur, cm = levels[-1]
    est = cur / np.maximum(cm, 1e-6)[..., None]
    empty = cm <= 1e-6
    if empty.any():
        mean = cur.reshape(-1, cur.shape[-1]).sum(0) / max(float(cm.sum()), 1e-6)
        est = np.where(empty[..., None], mean, est)
    for cur, cm in reversed(levels[:-1]):
        up = cv2.resize(est, (cur.shape[1], cur.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(cm, 0, 1)[..., None]
        est = cur / np.maximum(cm, 1e-6)[..., None] * a + up * (1 - a)
    out = img.copy()
    out[~valid] = est[~valid]
    return out


def pyr_down(img: np.ndarray, periodic: bool) -> np.ndarray:
    if not periodic:
        return cv2.pyrDown(img)
    p = 4
    d = cv2.pyrDown(np.concatenate([img[:, -p:], img, img[:, :p]], axis=1))
    return d[:, p // 2 : p // 2 + img.shape[1] // 2]


def pyr_up(img: np.ndarray, size: tuple[int, int], periodic: bool) -> np.ndarray:
    h, w = size
    if not periodic:
        return cv2.pyrUp(img, dstsize=(w, h))
    p = 4
    u = cv2.pyrUp(np.concatenate([img[:, -p:], img, img[:, :p]], axis=1), dstsize=(w + 4 * p, h))
    return u[:, 2 * p : 2 * p + w]


def blend(
    al: Alignment,
    ph: Photometric,
    labels: np.ndarray,
    W: int,
    H: int,
    center_lon: float,
    levels: int,
    load_src: Callable[[int], np.ndarray],
    progress: Callable[[float], None] | None = None,
    log: Log = print,
    log_domain: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (linear float32 panorama H x W x 3, coverage H x W).

    ``labels`` may be at lower resolution than the output (nearest upsampling). W and H must be
    multiples of ``2 ** levels``.
    """
    t0 = time.time()
    L = levels
    unit = 2**L
    if W % unit or H % unit:
        raise ValueError(f"output size {W}x{H} must be a multiple of {unit}")
    Hs, Ws = labels.shape
    acc = [np.zeros((H >> l, W >> l, 3), np.float32) for l in range(L + 1)]
    wsum = [np.zeros((H >> l, W >> l), np.float32) for l in range(L + 1)]
    boxes = photo_boxes(al, W, H, center_lon, margin=unit // 2, align_to=unit)
    n = len(al.rotations)
    for k in range(n):
        if progress:
            progress(k / n)
        x0, y0, w, h, full = boxes[k]
        ys = np.minimum(((np.arange(y0, y0 + h) + 0.5) * Hs / H).astype(np.int64), Hs - 1)
        xs = (((np.arange(x0, x0 + w) % W) + 0.5) * Ws / W).astype(np.int64) % Ws
        lmask = labels[ys[:, None], xs[None, :]] == k
        if not lmask.any():
            continue
        wp = warp_photo(al, ph, k, load_src(k), W, H, center_lon, boxes[k])
        mask = (lmask & wp.valid).astype(np.float32)
        img = push_pull_fill(wp.img, wp.valid)
        if log_domain:
            img = np.log(np.maximum(img, 0) + LOG_EPS)
        del wp
        g, m = img, mask
        for l in range(L + 1):
            if l < L:
                g_next = pyr_down(g, full)
                lap = g - pyr_up(g_next, g.shape[:2], full)
            else:
                lap = g
            scatter_add_wrap(acc[l], y0 >> l, x0 >> l, lap * m[..., None])
            scatter_add_wrap(wsum[l], y0 >> l, x0 >> l, m)
            if l < L:
                g = g_next
                m = pyr_down(m, full)

    res: np.ndarray | None = None
    for l in range(L, -1, -1):
        band = acc[l] / np.maximum(wsum[l], 1e-8)[..., None]
        res = band if res is None else pyr_up(res, band.shape[:2], True) + band
    assert res is not None
    cov = (wsum[0] > 1e-3).astype(np.float32)
    if log_domain:
        for y in range(0, H, 512):  # in strips to keep peak memory down on big canvases
            sl = res[y : y + 512]
            np.exp(sl, out=sl)
            sl -= LOG_EPS
        res[cov < 0.5] = 0
    log(f"blend: {W}x{H}, {L} levels{' (log)' if log_domain else ''} ({time.time() - t0:.1f}s)")
    return np.maximum(res, 0, out=res), cov


def feather_blend(
    al: Alignment,
    ph: Photometric,
    W: int,
    H: int,
    center_lon: float,
    load_src: Callable[[int], np.ndarray],
    progress: Callable[[float], None] | None = None,
    log: Log = print,
) -> tuple[np.ndarray, np.ndarray]:
    """The naive alternative to seams + multi-band: every photo averaged in, weighted by its
    distance from the photo edge. Kept for comparisons; any misregistration shows as ghosting."""
    t0 = time.time()
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    boxes = photo_boxes(al, W, H, center_lon, margin=2)
    n = len(al.rotations)
    for k in range(n):
        if progress:
            progress(k / n)
        wp = warp_photo(al, ph, k, load_src(k), W, H, center_lon, boxes[k], want_edge=True)
        assert wp.edge is not None
        scatter_add_wrap(acc, wp.y0, wp.x0, wp.img * wp.edge[..., None])
        scatter_add_wrap(wsum, wp.y0, wp.x0, wp.edge)
    cov = (wsum > 1e-6).astype(np.float32)
    res = acc / np.maximum(wsum, 1e-6)[..., None]
    log(f"feather blend: {W}x{H} ({time.time() - t0:.1f}s)")
    return res, cov
