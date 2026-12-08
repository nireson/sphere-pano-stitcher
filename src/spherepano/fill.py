"""Filling areas no photo covers (usually the sky straight above the drone).

The hole is reprojected into a pole-centred azimuthal-equidistant image, filled with a harmonic
(membrane) interpolation of the low-passed surrounding sky solved coarse-to-fine, and mapped back.
Unlike filling in equirectangular space this gives a smooth dome with no radial streaks. The fill
starts a little inside the photos' coverage edge (where the outermost pixels are least reliable)
and is feathered over a few degrees, so the edge doesn't show.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .align import Log


def harmonic_fill(img: np.ndarray, known: np.ndarray, iters_fine: int = 60) -> np.ndarray:
    """Membrane (Laplace) interpolation of ``img`` where ``~known``; coarse-to-fine Jacobi."""
    levels = []
    cur, km = img.astype(np.float32), known.astype(np.float32)
    while True:
        levels.append((cur, km))
        if min(cur.shape[:2]) < 8:
            break
        c2 = cv2.pyrDown(cur * km[..., None])
        k2 = cv2.pyrDown(km)
        cur = c2 / np.maximum(k2, 1e-6)[..., None]
        km = (k2 > 0.5).astype(np.float32)
    est: np.ndarray | None = None
    for li in range(len(levels) - 1, -1, -1):
        cur, km = levels[li]
        kb = km > 0.5
        if est is None:
            mean = cur[kb].mean(0) if kb.any() else np.zeros(cur.shape[-1], np.float32)
            est = np.where(kb[..., None], cur, mean)
        else:
            up = cv2.resize(est, (cur.shape[1], cur.shape[0]), interpolation=cv2.INTER_LINEAR)
            est = np.where(kb[..., None], cur, up)
        unk = ~kb
        if not unk.any():
            continue
        for _ in range(iters_fine if li == 0 else 40):
            pad = cv2.copyMakeBorder(est, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
            avg = 0.25 * (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:])
            est = np.where(unk[..., None], avg, est)
    assert est is not None
    return est


def _fill_cap(
    out: np.ndarray,
    pano: np.ndarray,
    coverage: np.ndarray,
    pole: int,
    far_deg: float,
    feather_deg: float,
    erode_deg: float = 0.6,
    smooth_deg: float = 2.5,
) -> tuple[int, int]:
    """Fill the hole around one pole in place; returns the equirect rows that were rewritten."""
    H, W = coverage.shape
    cap = min(80.0, far_deg + 12.0)  # angular radius of the working cap, degrees from the pole
    P = int(min(2048, max(256, round(W * cap / 360.0) * 2)))
    ax = (np.arange(P) + 0.5) / P * 2 - 1
    X, Y = np.meshgrid(ax, ax)
    rho = np.sqrt(X * X + Y * Y) * cap
    phi = np.arctan2(X, -Y) if pole > 0 else np.arctan2(X, Y)
    lat = (90 - rho) if pole > 0 else (rho - 90)
    mx = (((phi / (2 * math.pi)) % 1.0) * W - 0.5).astype(np.float32)
    my = np.clip((90 - lat) / 180 * H - 0.5, 0, H - 1).astype(np.float32)
    pol = cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    polc = cv2.remap(coverage.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    px_per_deg = P / (2 * cap)
    # Trust the photos only a little inside their coverage edge: the outermost pixels of the top
    # row are partially covered, carry the most vignetting correction and the blend's boundary
    # ringing. Seeding the membrane with them draws bright radial streaks into the dome.
    covered = (polc > 0.99).astype(np.uint8)
    e = max(1, round(erode_deg * px_per_deg))
    covered = cv2.erode(covered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    known = (covered > 0) | (rho > cap)
    logpol = np.log(np.maximum(pol, 1e-5)).astype(np.float32)
    # The membrane gets a low-passed boundary: individual cloud edges would otherwise be smeared
    # into radial streaks all the way to the pole. (Mirroring cloud texture inward was tried and
    # dropped: it drew a visible ring and streaks at the coverage edge.)
    sigma = max(1.0, smooth_deg * px_per_deg)
    km = known.astype(np.float32)
    low = cv2.GaussianBlur(logpol * km[..., None], (0, 0), sigma)
    low /= np.maximum(cv2.GaussianBlur(km, (0, 0), sigma), 1e-4)[..., None]
    base = np.where(known[..., None], low, logpol)
    filled = np.exp(harmonic_fill(base, known))
    dist = cv2.distanceTransform(known.astype(np.uint8), cv2.DIST_L2, 5) * (2 * cap / P)
    alpha = np.clip(dist / feather_deg, 0, 1)
    alpha = alpha * alpha * (3 - 2 * alpha)  # 1 = keep the photo
    mixed = filled * (1 - alpha[..., None]) + pol * alpha[..., None]

    r0 = 0 if pole > 0 else math.floor((180 - cap) / 180 * H)
    r1 = math.ceil(cap / 180 * H) if pole > 0 else H
    r0, r1 = max(0, r0), min(H, r1)
    lat_e = 90 - (np.arange(r0, r1) + 0.5) / H * 180
    lon_e = (np.arange(W) + 0.5) / W * 2 * math.pi
    LON, LAT = np.meshgrid(lon_e, lat_e)
    rr = ((90 - LAT) if pole > 0 else (LAT + 90)) / cap
    px = ((np.sin(LON) * rr + 1) / 2 * P - 0.5).astype(np.float32)
    py = (((-np.cos(LON) if pole > 0 else np.cos(LON)) * rr + 1) / 2 * P - 0.5).astype(np.float32)
    back = cv2.remap(mixed.astype(np.float32), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a_back = cv2.remap(
        alpha.astype(np.float32), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0
    )
    a = np.where(coverage[r0:r1] < 0.5, 0.0, a_back)[..., None]
    out[r0:r1] = out[r0:r1] * a + back * (1 - a)
    return r0, r1


def fill_holes(
    pano: np.ndarray, coverage: np.ndarray, feather_deg: float = 4.0, log: Log = print
) -> tuple[np.ndarray, dict[str, Any]]:
    """pano: H x W x 3 linear float; coverage: H x W in [0, 1]. Returns the filled pano and info."""
    H, W = coverage.shape
    hole = coverage < 0.5
    info: dict[str, Any] = {"hole_fraction": float(hole.mean())}
    if not hole.any():
        return pano, info
    lat_rows = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    rows_with_hole = hole.any(axis=1)
    out = pano.copy()
    for pole in (+1, -1):
        sel = rows_with_hole & ((lat_rows > 20) if pole > 0 else (lat_rows < -20))
        if not sel.any():
            continue
        hole_lats = lat_rows[sel]
        far = 90 - (hole_lats.min() if pole > 0 else -hole_lats.max())
        r0, r1 = _fill_cap(out, pano, coverage, pole, far, feather_deg)
        hole[r0:r1] = False
        info["zenith_hole_deg" if pole > 0 else "nadir_hole_deg"] = round(float(far), 2)
        log(f"fill: {'zenith' if pole > 0 else 'nadir'} hole reaching {far:.1f} deg from the pole")

    # small interior gaps: harmonic fill in equirect space
    if hole.any():
        num, lab_img, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
        for c in range(1, num):
            x, y, w, h, area = stats[c]
            if area > 0.03 * H * W:
                continue  # a big missing region (partial panorama): don't invent half a world
            pad = max(16, max(w, h) // 2)
            ya, yb = max(0, y - pad), min(H, y + h + pad)
            xs = np.arange(x - pad, x + w + pad) % W
            sub = out[ya:yb][:, xs]
            known = lab_img[ya:yb][:, xs] != c
            f = np.exp(harmonic_fill(np.log(np.maximum(sub, 1e-5)), known))
            out[np.ix_(np.arange(ya, yb), xs)] = np.where(known[..., None], sub, f)
        info["gaps_filled"] = int(num - 1)
    return out, info
