"""Filling areas no photo covers (usually the sky straight above the drone).

The hole is reprojected into a pole-centred azimuthal-equidistant image and filled with a harmonic
(membrane) interpolation, solved coarse-to-fine, of a *sky prior*: the clear-sky colour around the
hole in each azimuth (clouds rejected by a per-azimuth low percentile, then smoothed around the
circle), continued with the sky's own elevation gradient. Unlike filling in equirectangular space
this gives a smooth dome with no radial streaks, and unlike seeding the membrane with the raw
boundary it doesn't draw clouds touching the edge up into the dome. The photos are trusted from a
little inside their coverage edge and feathered into the fill over about 10 degrees, along an
irregular front so cloud tops thin out instead of being cut along one line. Near the edge the fill
also follows the photos' broad brightness (``photo_trend``), so a steep real gradient, such as an
overcast deck brightening towards a low sun, is not flattened and then released as a contour.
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


def _circular_smooth(v: np.ndarray, sigma_bins: float) -> np.ndarray:
    """Gaussian smoothing of per-azimuth values (bins x channels) on a circle."""
    n = len(v)
    k = np.arange(-n // 2, n - n // 2)
    g = np.exp(-0.5 * (k / max(sigma_bins, 1e-3)) ** 2)
    g /= g.sum()
    G = np.fft.rfft(np.fft.ifftshift(g))
    return np.fft.irfft(np.fft.rfft(v, axis=0) * G[:, None], n=n, axis=0)


def _circular_running_median(v: np.ndarray, half: int) -> np.ndarray:
    """Median of ``v[i-half .. i+half]`` on a circle, ignoring NaN (bins no photo reaches)."""
    n = len(v)
    idx = (np.arange(n)[:, None] + np.arange(-half, half + 1)[None, :]) % n
    win = v[idx]
    out = np.full(n, np.nan)
    has = ~np.isnan(win).all(axis=1)
    out[has] = np.nanmedian(win[has], axis=1)
    return np.where(np.isnan(out), np.nanmedian(v), out)


def sky_prior(
    logpol: np.ndarray,
    band: np.ndarray,
    phi: np.ndarray,
    depth: np.ndarray,
    bins: int = 72,
    clear_pct: float = 30.0,
    smooth_deg: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Cloud-rejecting sky colour around the hole, per azimuth bin, plus its trend with elevation.

    ``band``: trusted pixels just outside the hole; ``depth``: their distance from the hole in
    degrees. In each azimuth bin only the darkest ``clear_pct`` percent are kept: under broken cloud
    those are the clear sky, under even overcast they are still the cloud deck, so the prior is the
    background the dome should continue, not the brightest thing touching the edge. Returns
    (per-bin log colour, log-colour change per degree towards the pole, number of clear pixels).
    """
    C = logpol.shape[-1]
    b = ((phi[band] / (2 * math.pi)) % 1.0 * bins).astype(int) % bins
    col = logpol[band]
    dep = depth[band]
    lum = col.mean(1)
    prior = np.full((bins, C), np.nan, np.float64)
    clear = np.zeros(len(b), bool)
    for i in range(bins):
        sel = np.flatnonzero(b == i)
        if len(sel) < 4:
            continue
        lo = sel[lum[sel] <= np.percentile(lum[sel], clear_pct)]
        clear[lo] = True
        prior[i] = col[lo].mean(0)
    ok = ~np.isnan(prior[:, 0])
    if not ok.any():
        return np.zeros((bins, C)), np.zeros(C), 0
    # Under heavy cloud even the darkest part of a bin can be cloud, which would paint a pale or
    # grey wedge into the dome. Bins well above the typical clear sky are re-estimated from their
    # neighbours instead. "Well above" is measured against a running median over +-60 deg, not the
    # median of the whole circle: a cloud wedge is narrow and stands out of it, while the broad
    # glow on the sun's side of an overcast sky is the real background and is kept. Rejecting that
    # glow (as a whole-circle median did) painted a dark cap that met the bright cloud deck along a
    # visible contour.
    lum_bins = prior[:, :].mean(1)
    too_bright = ok & (lum_bins > _circular_running_median(lum_bins, round(60 / (360.0 / bins))) + 0.15)
    if too_bright.sum() < ok.sum() // 2:
        prior[too_bright] = np.nan
        ok &= ~too_bright
    if not ok.all():  # azimuths no photo reaches: interpolate around the circle
        idx = np.arange(bins)
        for c in range(C):
            prior[:, c] = np.interp(idx, idx[ok], prior[ok, c], period=bins)
    prior = _circular_smooth(prior, smooth_deg / (360.0 / bins))
    # How the clear sky changes with elevation in the band (it usually deepens towards the zenith):
    # the clear-sky colour of 1-degree rings at increasing distance from the hole, fitted by a line.
    slope = np.zeros(C)
    ring = np.floor(dep).astype(int)
    xs, ys = [], []
    for r in range(int(ring.max()) + 1 if len(ring) else 0):
        sel = ring == r
        if sel.sum() < 50:
            continue
        lo = sel & (lum <= np.percentile(lum[sel], clear_pct))
        xs.append(dep[lo].mean())
        ys.append(col[lo].mean(0))
    if len(xs) >= 3:
        x = np.array(xs) - np.mean(xs)
        y = np.array(ys)
        slope = -(x[:, None] * (y - y.mean(0))).sum(0) / max((x * x).sum(), 1e-9)
    return prior, np.clip(slope, -0.012, 0.012), int(clear.sum())


def photo_trend(
    logpol: np.ndarray,
    base_log: np.ndarray,
    known: np.ndarray,
    band: np.ndarray,
    phi: np.ndarray,
    inside: np.ndarray,
    px_per_deg: float,
    blur_deg: float = 3.0,
    margin: float = 0.3,
    decay_deg: float = 8.0,
    bins: int = 72,
    clear_pct: float = 30.0,
) -> np.ndarray:
    """Log offset that makes the fill follow the photos' broad brightness near the coverage edge.

    The feather mixes the photos into a fill that is flat in elevation. Where the real sky has a
    steep gradient near the edge (an overcast deck brightening towards a low sun), that mix
    flattened the gradient over the feather and released it at the feather's end, which drew the
    coverage edge as a soft contour across the clouds. This offset is the photo-minus-fill residual,
    blurred over ``blur_deg`` so no single cloud survives, and limited to ``margin`` above or below
    the clear-sky residual (``clear_pct`` percentile per azimuth, then a running median over
    +-60 deg), so a narrow bright cloud cannot pull a plume into the dome (a broad glow passes).
    Inside the hole it is continued by a membrane and fades out over ``decay_deg``, so the dome away
    from the edge is still the sky prior.
    """
    resid = (logpol - base_log).mean(-1)
    sig = max(1.0, blur_deg * px_per_deg)
    depth = cv2.distanceTransform(known.astype(np.uint8), cv2.DIST_L2, 5) / px_per_deg

    def smooth(weight: np.ndarray) -> np.ndarray:
        w = weight.astype(np.float32)
        num = cv2.GaussianBlur(resid * w, (0, 0), sig)
        den = cv2.GaussianBlur(w, (0, 0), sig)
        return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0).astype(np.float32)

    # A blur near the edge leans on the deeper (here brighter) pixels; the value the hole continues
    # from is taken from the outermost ring only, and the two meet over ``blur_deg``.
    edge = known & (depth <= 1.5)
    lp_deep, lp_edge = smooth(known), smooth(edge)
    t = np.clip(depth / blur_deg, 0.0, 1.0)
    lp = lp_edge + (lp_deep - lp_edge) * (t * t * (3 - 2 * t))
    b = ((phi / (2 * math.pi)) % 1.0 * bins).astype(int) % bins
    med = np.full(bins, np.nan)
    rb, bb = resid[band], b[band]
    for i in range(bins):
        sel = rb[bb == i]
        if len(sel) >= 4:
            med[i] = np.percentile(sel, clear_pct)
    if np.isnan(med).all():
        return np.zeros_like(base_log)
    broad = _circular_running_median(med, round(60 / (360.0 / bins)))[b]
    lp = np.clip(lp, broad - margin, broad + margin)
    seed = known & (depth <= 3 * blur_deg)  # a ring wide enough to survive the coarse levels
    # three identical channels: cv2.pyrDown drops a singleton channel axis
    seed_img = np.repeat(np.where(seed, lp, 0.0)[..., None], 3, axis=2).astype(np.float32)
    ext = harmonic_fill(seed_img, seed)[..., 0]
    off = np.where(known, lp, ext * np.exp(-inside / decay_deg))
    return off[..., None].astype(np.float32)


def _fill_cap(
    out: np.ndarray,
    pano: np.ndarray,
    coverage: np.ndarray,
    pole: int,
    far_deg: float,
    feather_deg: float,
    erode_deg: float = 0.6,
    band_deg: float = 8.0,
    trend_deg: float = 15.0,
) -> tuple[int, int]:
    """Fill the hole around one pole in place; returns the equirect rows that were rewritten."""
    H, W = coverage.shape
    # angular radius of the working cap, degrees from the pole: the hole plus the feather and margin
    cap = min(max(80.0, far_deg + feather_deg + 2.0), 100.0) if far_deg > 68.0 else min(80.0, far_deg + 12.0)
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
    deg_per_px = 1.0 / px_per_deg
    # Trust the photos only a little inside their coverage edge: the outermost pixels of the top
    # row are partially covered, carry the most vignetting correction and the blend's boundary
    # ringing.
    covered = (polc > 0.99).astype(np.uint8)
    e = max(1, round(erode_deg * px_per_deg))
    covered = cv2.erode(covered, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    # Outside the working cap counts as known only where a photo covers it: on a partial set the
    # uncovered horizon must not feed black into the dome.
    known = (covered > 0) | ((rho > cap) & (polc > 0.5))
    logpol = np.log(np.maximum(pol, 1e-5)).astype(np.float32)
    depth = cv2.distanceTransform(known.astype(np.uint8), cv2.DIST_L2, 5) * deg_per_px  # into the photos
    inside = cv2.distanceTransform((~known).astype(np.uint8), cv2.DIST_L2, 5) * deg_per_px  # into the hole

    # The membrane is solved from a sky prior, not from the raw boundary. Seeding it with the
    # boundary pixels drew every cloud that touches the coverage edge up into the dome as a soft
    # white plume. The prior keeps only the clear sky in each azimuth, smoothed over ~20 deg; the
    # actual photo pixels come back in through the feather below.
    band = known & (covered > 0) & (depth <= band_deg) & (rho <= cap)
    prior, slope, _ = sky_prior(logpol, band, phi, depth)
    bins = len(prior)
    pb = (((phi / (2 * math.pi)) % 1.0) * bins).astype(np.float32)
    i0 = np.floor(pb).astype(int) % bins
    t = (pb - np.floor(pb))[..., None]
    prior_img = (prior[i0] * (1 - t) + prior[(i0 + 1) % bins] * t).astype(np.float32)
    filled_log = harmonic_fill(np.where(known[..., None], prior_img, 0).astype(np.float32), known)
    # continue the sky's elevation trend into the hole, levelling off over ``trend_deg``
    trend = trend_deg * (1 - np.exp(-inside / trend_deg))
    base_log = filled_log + trend[..., None] * slope[None, None, :].astype(np.float32)
    base_log = base_log + photo_trend(logpol, base_log, known, band, phi, inside, px_per_deg)
    filled = np.exp(base_log)

    # Feather the photos into the fill in the log domain, so cloud contrast fades rather than being
    # cut. A fade that only follows the distance from the coverage edge draws that edge as a
    # straight line through every cloud, so the fade front is made irregular: bright cloud cores
    # reach further towards the edge than thin cloud and clear sky, and a slow wobble along the
    # azimuth keeps the front from running parallel to the edge.
    log_fill = np.log(np.maximum(filled, 1e-5))
    cloud = np.clip((logpol - log_fill).mean(-1) / 0.6, 0.0, 1.0)
    # a fixed-seed smooth noise field (features ~4 deg across) so the fade front is patchy
    rng = np.random.default_rng(7)
    sig = max(1.0, 4.0 * px_per_deg)
    small = max(8, round(P / sig))
    noise = cv2.resize(rng.standard_normal((small, small)).astype(np.float32), (P, P), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (0, 0), sig / 2)
    noise /= max(float(noise.std()), 1e-6)
    d = np.clip(depth / feather_deg, 0.0, 1.0)
    a = d + (0.25 * noise - 0.15 * cloud) * d * (1 - d) * 4  # the irregularity vanishes at both ends
    alpha = np.clip(a, 0.0, 1.0)
    alpha = alpha * alpha * (3 - 2 * alpha)  # 1 = keep the photo
    alpha[~known] = 0.0
    mixed = filled * (1 - alpha[..., None]) + pol * alpha[..., None]  # thin cloud mixes linearly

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


ZENITH_REACH_LIMIT = 87.0  # a hole running further than this from the pole is a missing sector


def _pole_reach(hole: np.ndarray, lat_rows: np.ndarray, pole: int) -> np.ndarray:
    """Per column, how far (degrees from the pole) the hole runs unbroken from that pole."""
    h = hole if pole > 0 else hole[::-1]
    lats = lat_rows if pole > 0 else -lat_rows[::-1]
    # index of the first covered row from the pole; a column with no cover runs all the way
    first = np.where(h.all(axis=0), len(lats), np.argmin(h, axis=0))
    return np.where(first > 0, 90.0 - lats[np.maximum(first - 1, 0)], 0.0)


MAX_GAP_DEG = 5.0  # interior gaps thinner than this are filled (one missing frame leaves ~40 deg)


def fill_holes(
    pano: np.ndarray, coverage: np.ndarray, feather_deg: float = 10.0, log: Log = print
) -> tuple[np.ndarray, dict[str, Any]]:
    """pano: H x W x 3 linear float; coverage: H x W in [0, 1]. Returns the filled pano and info."""
    H, W = coverage.shape
    hole = coverage < 0.5
    info: dict[str, Any] = {"hole_fraction": float(hole.mean())}
    if not hole.any():
        return pano, info
    lat_rows = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    # A polar hole is one that takes most of its rows. A sector missing from a partial set takes
    # only some of each row; it must not drag the cap fill down towards the horizon.
    rows_with_hole = hole.mean(axis=1) > 0.5
    out = pano.copy()
    for pole in (+1, -1):
        sel = rows_with_hole & ((lat_rows > 20) if pole > 0 else (lat_rows < -20))
        if not sel.any():
            continue
        hole_lats = lat_rows[sel]
        far = 90 - (hole_lats.min() if pole > 0 else -hole_lats.max())
        # A ragged edge: where some photos of the upper row are missing, the hole reaches much
        # further down in those directions than the row rule above sees. The working cap has to
        # take in the whole hole plus the feather, or its rim cuts the clouds of the row below
        # along a straight line. Columns whose hole runs on below the horizon are a missing
        # sector, not a missing upper photo, and stay out of it (they are left black below).
        reach = _pole_reach(hole, lat_rows, pole)
        ragged = reach[reach < ZENITH_REACH_LIMIT]
        far_cols = float(ragged.max()) if len(ragged) else 0.0
        if far_cols > far + 10.0:
            short = float((reach > far + 10.0).mean())
            info["ragged_edge"] = {
                "azimuth_fraction": round(short, 3),
                "lowest_deg": round(90 - far_cols, 1),
            }
            log(
                f"fill: {'upper' if pole > 0 else 'lower'} row incomplete: {short:.0%} of directions have no "
                f"photo beyond {90 - far_cols:.0f} deg {'elevation' if pole > 0 else 'below the horizon'}"
            )
            far = far_cols
        r0, r1 = _fill_cap(out, pano, coverage, pole, far, feather_deg)
        hole[r0:r1] = False
        info["zenith_hole_deg" if pole > 0 else "nadir_hole_deg"] = round(float(far), 2)
        log(f"fill: {'zenith' if pole > 0 else 'nadir'} hole reaching {far:.1f} deg from the pole")

    # Interior gaps. Thin ones (seams between photos, the ragged edge of the coverage) get a
    # harmonic fill in equirect space. A wide missing sector (a partial set) stays black and is
    # reported: a smooth fill across it reads as a smeared column, not as a choice. "Wide" is
    # whatever survives a morphological opening with a MAX_GAP_DEG square, so a thin sliver that
    # happens to touch a wide sector is still filled.
    if hole.any():
        k = max(3, round(MAX_GAP_DEG * W / 360))
        h8 = hole.astype(np.uint8)
        wide = cv2.morphologyEx(h8, cv2.MORPH_OPEN, np.ones((k, k), np.uint8), borderType=cv2.BORDER_REPLICATE)
        wide = (cv2.dilate(wide, np.ones((3, 3), np.uint8)) > 0) & hole
        thin = hole & ~wide
        num, lab_img, stats, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
        for c in range(1, num):
            x, y, w, h, _area = stats[c]
            pad = max(16, max(w, h) // 2) if w < W // 2 else 16
            ya, yb = max(0, y - pad), min(H, y + h + pad)
            xs = np.arange(x - pad, x + w + pad) % W if w < W // 2 else np.arange(W)
            sub = out[ya:yb][:, xs]
            known = ~hole[ya:yb][:, xs]
            f = np.exp(harmonic_fill(np.log(np.maximum(sub, 1e-5)), known))
            mine = (lab_img[ya:yb][:, xs] == c)[..., None]
            out[np.ix_(np.arange(ya, yb), xs)] = np.where(mine, f, sub)
        info["gaps_filled"] = int(num - 1)
        left = int(wide.sum())
        if left:
            info["left_black_fraction"] = round(left / (H * W), 4)
            log(f"fill: {left / (H * W):.1%} of the image has no photo and is too large to fill; left black")
    return out, info
