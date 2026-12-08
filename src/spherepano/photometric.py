"""Exposure, white balance and vignetting compensation, plus tone mapping back to 8 bits.

Drone sphere panoramas are shot with auto exposure, so neighbouring frames can differ by several
stops (sky frames vs. ground frames). From the overlaps we estimate, in linear light, a per-photo
exposure gain, a small per-channel white-balance offset and a shared radial vignetting curve,
using the EXIF exposure (shutter x ISO / f-number^2) as a prior. The composite is then a
consistent radiance map that is tone mapped with a soft highlight shoulder instead of clipping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .align import Alignment, Log
from .geometry import FloatArray
from .metadata import Photo
from .projection import dirs_to_pixels, pixels_to_dirs

# ------------------------------------------------------------------------------------------
# sRGB transfer


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, None).astype(np.float32)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


_LUT8 = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)


def u8_to_linear(img: np.ndarray) -> np.ndarray:
    return _LUT8[img]


# ------------------------------------------------------------------------------------------


@dataclass
class Photometric:
    """log-gain per photo and channel (BGR), log-vignetting ``a1 r^2 + a2 r^4`` (r = radius / half diagonal)."""

    log_gain: FloatArray  # (n, 3)
    vig: tuple[float, float]
    ref: float  # log of the reference exposure
    half_diag: float
    cx: float
    cy: float

    def scale_for(self, k: int) -> np.ndarray:
        """Multiplier (BGR) that turns linear photo values into reference radiance."""
        return np.exp(self.ref - self.log_gain[k]).astype(np.float32)

    def devignette_map(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        r2 = np.minimum(((u - self.cx) ** 2 + (v - self.cy) ** 2) / self.half_diag**2, 4.0)
        return np.exp(-(self.vig[0] * r2 + self.vig[1] * r2 * r2)).astype(np.float32)

    def to_json(self) -> dict[str, object]:
        return {"log_gain": np.asarray(self.log_gain).tolist(), "vig": list(self.vig), "ref": self.ref}

    @staticmethod
    def identity(n: int, al: Alignment) -> Photometric:
        return Photometric(np.zeros((n, 3)), (0.0, 0.0), 0.0, math.hypot(al.width, al.height) / 2, al.cx, al.cy)


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    mu = u.astype(np.float32).reshape(-1, 1)
    mv = v.astype(np.float32).reshape(-1, 1)
    out = cv2.remap(img, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(len(u), -1)


def _overlap_samples(al: Alignment, thumbs: list[np.ndarray]):
    """Log-ratio samples of the same scene point seen in two photos (smooth, well-exposed areas only)."""
    n = len(thumbs)
    th, tw = thumbs[0].shape[:2]
    s = tw / al.width
    half_diag = math.hypot(al.width, al.height) / 2
    blurred = [cv2.GaussianBlur(t, (0, 0), 1.5) for t in thumbs]
    lin = [u8_to_linear(b) for b in blurred]
    grads = []
    for b in blurred:
        g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
        grads.append(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)))

    step = 6
    gy, gx = np.mgrid[step // 2 : th : step, step // 2 : tw : step]
    tu, tv = gx.ravel().astype(np.float64), gy.ravel().astype(np.float64)
    fu, fv = (tu + 0.5) / s - 0.5, (tv + 0.5) / s - 0.5
    margin = 0.03
    inner_a = (tu > margin * tw) & (tu < (1 - margin) * tw) & (tv > margin * th) & (tv < (1 - margin) * th)
    ra = ((fu - al.cx) ** 2 + (fv - al.cy) ** 2) / half_diag**2
    fwd = [r[:, 2] for r in al.rotations]

    rows_a, rows_b, ra2, rb2, ys = [], [], [], [], []
    for a in range(n):
        dirs = pixels_to_dirs(al, a, fu, fv)
        ca = lin[a][tv.astype(int), tu.astype(int)]
        ga = grads[a][tv.astype(int), tu.astype(int)]
        for b in range(a + 1, n):
            if fwd[a] @ fwd[b] < 0:
                continue
            ub, vb, ok = dirs_to_pixels(al, b, dirs, scale=s)
            ok &= inner_a & (ub > margin * tw) & (ub < (1 - margin) * tw) & (vb > margin * th)
            ok &= vb < (1 - margin) * th
            if ok.sum() < 40:
                continue
            idx = np.nonzero(ok)[0]
            cb = _bilinear(lin[b], ub[idx], vb[idx])
            gb = _bilinear(grads[b], ub[idx], vb[idx])[:, 0]
            cA = ca[idx]
            good = (cA.min(1) > 0.004) & (cb.min(1) > 0.004) & (cA.max(1) < 0.80) & (cb.max(1) < 0.80)
            good &= (ga[idx] < 40) & (gb < 40)
            if good.sum() < 30:
                continue
            idx2 = idx[good]
            fub = (ub[idx][good] + 0.5) / s - 0.5
            fvb = (vb[idx][good] + 0.5) / s - 0.5
            rb = ((fub - al.cx) ** 2 + (fvb - al.cy) ** 2) / half_diag**2
            y = np.log(cA[good]) - np.log(cb[good])
            k = len(idx2)
            sel = np.random.default_rng(a * 997 + b).choice(k, 600, replace=False) if k > 600 else np.arange(k)
            rows_a.append(np.full(len(sel), a))
            rows_b.append(np.full(len(sel), b))
            ra2.append(ra[idx2][sel])
            rb2.append(rb[sel])
            ys.append(y[sel])
    if not ys:
        return None
    return (
        np.concatenate(rows_a),
        np.concatenate(rows_b),
        np.concatenate(ra2),
        np.concatenate(rb2),
        np.concatenate(ys),
    )


def estimate(photos: list[Photo], al: Alignment, thumbs: list[np.ndarray], log: Log = print) -> Photometric:
    """Robust (Cauchy IRLS) linear least squares for gains, white balance and vignetting.

    Per sample and channel c:
    ``log(a_c) - log(b_c) = (G_a + g_ac + V(r_a)) - (G_b + g_bc + V(r_b))``
    """
    n = len(photos)
    half_diag = math.hypot(al.width, al.height) / 2
    ev = np.array([p.exposure_value if p.exposure_value is not None else np.nan for p in photos])
    have_ev = np.isfinite(ev)
    ev_prior = np.where(have_ev, ev * math.log(2), 0.0)
    if have_ev.any():
        ev_prior -= ev_prior[have_ev].mean()

    samples = _overlap_samples(al, thumbs)
    if samples is None:
        log("photometric: no overlap samples; using EXIF exposure only")
        lg = np.repeat(ev_prior[:, None], 3, 1)
        return Photometric(lg, (0.0, 0.0), float(lg.mean()), half_diag, al.cx, al.cy)
    A_idx, B_idx, RA, RB, Y = samples
    m = len(A_idx)

    nu = n + 3 * n + 2  # G (n), per-channel offsets (3n), a1, a2
    w = np.ones((m, 3))
    sol = np.zeros(nu)
    res = np.zeros((m, 3))
    sG = np.where(have_ev, 0.35, 3.0)
    for _ in range(8):
        AtA = np.zeros((nu, nu))
        Atb = np.zeros(nu)
        for c in range(3):
            cols = np.stack(
                [A_idx, B_idx, n + 3 * A_idx + c, n + 3 * B_idx + c, np.full(m, nu - 2), np.full(m, nu - 1)], 1
            )
            vals = np.stack([np.ones(m), -np.ones(m), np.ones(m), -np.ones(m), RA - RB, RA**2 - RB**2], 1)
            wc = w[:, c]
            blocks = vals[:, :, None] * vals[:, None, :] * wc[:, None, None]
            lin_idx = (cols[:, :, None] * nu + cols[:, None, :]).ravel()
            AtA += np.bincount(lin_idx, weights=blocks.ravel(), minlength=nu * nu).reshape(nu, nu)
            Atb += np.bincount(cols.ravel(), weights=(vals * (wc * Y[:, c])[:, None]).ravel(), minlength=nu)
        idx = np.arange(n)
        AtA[idx, idx] += 1 / sG**2
        Atb[:n] += ev_prior / sG**2
        AtA[np.arange(n, 4 * n), np.arange(n, 4 * n)] += 1 / 0.04**2
        for i in range(n):  # per-image channel offsets should sum to ~zero
            cidx = n + 3 * i + np.arange(3)
            AtA[np.ix_(cidx, cidx)] += 1 / 0.01**2 / 3
        AtA[nu - 2, nu - 2] += 1 / 0.4**2
        AtA[nu - 1, nu - 1] += 1 / 0.4**2
        sol = np.linalg.solve(AtA + 1e-9 * np.eye(nu), Atb)
        G, gm = sol[:n], sol[n : 4 * n].reshape(n, 3)
        a1, a2 = sol[nu - 2], sol[nu - 1]
        pred = (G[A_idx, None] + gm[A_idx] + (a1 * RA + a2 * RA**2)[:, None]) - (
            G[B_idx, None] + gm[B_idx] + (a1 * RB + a2 * RB**2)[:, None]
        )
        res = Y - pred
        w = 1.0 / (1.0 + (res / 0.06) ** 2)
    G, gm = sol[:n], sol[n : 4 * n].reshape(n, 3)
    # keep the radial correction modest and monotonic over the frame (r^2 in [0, 1])
    a1 = float(np.clip(sol[nu - 2], -0.8, 0.4))
    a2 = float(np.clip(sol[nu - 1], -0.4, 0.4))
    if (a1 + 2 * a2) * a1 < 0:
        a2 = -a1 / 2 * 0.9
    ref = float(np.median(G))
    log(
        f"photometric: {m:,} samples, residual MAD {np.median(np.abs(res)):.3f}, "
        f"gains {float((G - ref).min() / math.log(2)):+.2f}..{float((G - ref).max() / math.log(2)):+.2f} stops, "
        f"vignetting a1={a1:.3f} a2={a2:.3f}"
    )
    return Photometric(G[:, None] + gm, (a1, a2), ref, half_diag, al.cx, al.cy)


# ------------------------------------------------------------------------------------------
# Tone mapping


def tone_map(lin: np.ndarray, exposure: float = 1.0, knee: float = 0.72, white: float = 1.0) -> np.ndarray:
    """Linear radiance -> display sRGB in [0, 1], with an exponential shoulder above ``knee``."""
    x = lin * exposure
    span = white - knee
    y = np.where(x > knee, knee + span * (1 - np.exp(-(x - knee) / span)), x)
    return linear_to_srgb(np.clip(y, 0, 1))


def to_u8(srgb: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Quantise with triangular dither so smooth skies don't band."""
    rng = rng or np.random.default_rng(0)
    shape = srgb.shape[:2]
    noise = rng.random(shape, dtype=np.float32) - rng.random(shape, dtype=np.float32)
    out = srgb * 255.0 + 0.5 + noise[..., None] * 0.75
    return np.clip(out, 0, 255).astype(np.uint8)


def _box(img: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(img, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def _guided_self(p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Self-guided filter (He et al.): edge-preserving smoothing."""
    mean_p = _box(p, r)
    var = _box(p * p, r) - mean_p * mean_p
    a = var / (var + eps)
    b = mean_p - a * mean_p
    return _box(a, r) * p + _box(b, r)


def balance_field(
    pano_lin: np.ndarray,
    strength: float = 0.45,
    key: float | None = 0.18,
    work_w: int = 1024,
    white: float | None = 0.9,
    max_lift: float = 1.0,
) -> np.ndarray:
    """Low-resolution log-gain field that compresses large-scale brightness differences (bright sky
        vs. dark ground) by ``strength`` (0 = none, 1 = flatten) and sets the area-weighted log-average
        luminance to ``key`` (None keeps the photos' own exposure), then lifts dull scenes so their
    highlights reach ``white`` (linear, before the highlight shoulder). An edge-aware "dodge and burn"."""
    ww, wh = work_w, work_w // 2
    small = cv2.resize(pano_lin, (ww, wh), interpolation=cv2.INTER_AREA)
    Y = 0.0722 * small[..., 0] + 0.7152 * small[..., 1] + 0.2126 * small[..., 2]
    logY = np.log(np.maximum(Y, 1e-5)).astype(np.float32)
    r = max(4, ww // 48)
    pad = 3 * r
    ext = np.concatenate([logY[:, -pad:], logY, logY[:, :pad]], axis=1)  # wrap at +-180 degrees
    base = _guided_self(ext, r, 0.12)
    base = _guided_self(base, 2 * r, 0.25)[:, pad : pad + ww]
    lat = np.pi / 2 - (np.arange(wh) + 0.5) / wh * np.pi
    wts = np.repeat(np.cos(lat)[:, None], ww, 1)
    m = float((base * wts).sum() / wts.sum())
    out_log = -strength * (base - m)
    if key is not None:
        la = float(((logY + out_log) * wts).sum() / wts.sum())
        out_log += math.log(key) - la
        if white is not None:
            # A mid-grey key alone leaves a bright clear-sky scene dull: white clouds end up at ~175 of
            # 255. Lift the exposure (by at most ``max_lift`` stops) until the 99.5th percentile of
            # luminance reaches ``white``; scenes that already reach it are left alone.
            top = float(np.percentile(logY + out_log, 99.5))
            out_log += float(np.clip(math.log(white) - top, 0.0, max_lift * math.log(2)))
    return out_log.astype(np.float32)
