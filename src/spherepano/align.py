"""Aligning a photo set: features -> matches -> staged bundle adjustment -> levelling."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .bundle import NOMINAL_GROUND, BundleProblem, levenberg_marquardt
from .features import Features, Matches, candidate_pairs, detect, match_pair
from .geometry import DEG, FloatArray, pixel_to_cam, so3_exp, so3_log
from .metadata import METRES_PER_DEG_LAT, Photo, default_focal_px

Log = Callable[[str], None]
Progress = Callable[[str, float], None]

THUMB_WIDTH = 640
MAX_MATCHES_PER_PAIR = 600
CLOUD_TIME_GAP_S = 4.5


@dataclass
class Alignment:
    rotations: list[FloatArray]  # camera -> world
    centers: FloatArray  # (n, 3) camera centres, in units of the nominal ground distance
    plane_dist: float  # ground-plane distance below the panorama centre (same units)
    use_parallax: bool
    f: float  # focal length in full-resolution pixels
    cx: float
    cy: float
    k1: float
    k2: float
    width: int
    height: int
    stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    level: FloatArray = field(default_factory=lambda: np.eye(3))  # model world -> gravity-level world

    def to_json(self) -> dict[str, Any]:
        return {
            "rotations": [r.tolist() for r in self.rotations],
            "centers": np.asarray(self.centers).tolist(),
            "plane_dist": self.plane_dist,
            "use_parallax": self.use_parallax,
            "f": self.f,
            "cx": self.cx,
            "cy": self.cy,
            "k1": self.k1,
            "k2": self.k2,
            "width": self.width,
            "height": self.height,
            "level": np.asarray(self.level).tolist(),
            "stats": self.stats,
            "warnings": self.warnings,
        }


def load_image(path: str, full_width: int, target_width: int | None = None) -> np.ndarray:
    """Decode a JPEG, using libjpeg's fast 1/2, 1/4, 1/8 scaling when a smaller copy is wanted."""
    flag = cv2.IMREAD_COLOR
    if target_width:
        ratio = target_width / full_width
        if ratio <= 0.125:
            flag = cv2.IMREAD_REDUCED_COLOR_8
        elif ratio <= 0.25:
            flag = cv2.IMREAD_REDUCED_COLOR_4
        elif ratio <= 0.5:
            flag = cv2.IMREAD_REDUCED_COLOR_2
    im = cv2.imread(path, flag | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise OSError(f"Could not read {path}")
    if target_width and im.shape[1] > target_width + 2:
        th = round(target_width * im.shape[0] / im.shape[1])
        im = cv2.resize(im, (target_width, th), interpolation=cv2.INTER_AREA)
    return im


def _workers() -> int:
    return max(1, min(12, os.cpu_count() or 2))


def levelling(R0: list[FloatArray], R: FloatArray) -> tuple[FloatArray, float]:
    """Rotation that puts the solved model back on the gimbal's gravity reference.

    The bundle adjustment is free to tilt the whole rig slightly (on sloping ground a tilted ground
    plane fits better). Averaged over all frames, the gimbal knows where "up" is to a fraction of a
    degree, so only the tilt is corrected; heading stays as solved.
    """
    logs = np.array([so3_log(R0[k] @ R[k].T) for k in range(len(R0))])
    med = np.median(logs, axis=0)
    dist = np.linalg.norm(logs - med, axis=1)
    keep = dist < max(np.radians(1.5), 3 * np.median(dist))
    d = logs[keep].mean(axis=0) if keep.sum() >= 3 else med
    d[2] = 0.0
    return so3_exp(d), float(np.degrees(np.linalg.norm(d)))


def drift_prior(photos: list[Photo], unit_m: float) -> tuple[FloatArray, FloatArray]:
    """Camera-centre prior (mean, sigma) from the GPS and barometric altitude, in units of ``unit_m``."""
    n = len(photos)
    mean = np.zeros((n, 3))
    sig = np.zeros((n, 3))
    lat = np.array([p.lat if p.lat is not None else np.nan for p in photos], float)
    lon = np.array([p.lon if p.lon is not None else np.nan for p in photos], float)
    alt = np.array([p.rel_alt if p.rel_alt is not None else np.nan for p in photos], float)
    if np.isfinite(lat).all() and np.isfinite(lon).all():
        lat0, lon0 = lat.mean(), lon.mean()
        mean[:, 0] = (lon - lon0) * METRES_PER_DEG_LAT * math.cos(math.radians(lat0))
        mean[:, 1] = (lat - lat0) * METRES_PER_DEG_LAT
        sig[:, :2] = 1.2
    else:
        sig[:, :2] = 2.0
    if np.isfinite(alt).all():
        mean[:, 2] = alt - alt.mean()
        sig[:, 2] = 0.35
    else:
        sig[:, 2] = 1.0
    mean[:, :2] *= 0.5  # consumer GPS noise can exceed the real drift: shrink toward zero
    return mean / unit_m, sig / unit_m


def _detect_all(photos: list[Photo], progress: Progress) -> tuple[list[Features], list[np.ndarray]]:
    w, h = photos[0].width, photos[0].height
    feat_w = w // 2 if max(w, h) > 3000 else w
    scale = feat_w / w
    done = [0]

    def one(k: int) -> tuple[Features, np.ndarray]:
        im = load_image(photos[k].path, w, feat_w)
        if im.shape[1] != feat_w:
            im = cv2.resize(im, (feat_w, round(h * scale)), interpolation=cv2.INTER_AREA)
        fe = detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), scale)
        thumb = cv2.resize(im, (THUMB_WIDTH, round(THUMB_WIDTH * h / w)), interpolation=cv2.INTER_AREA)
        done[0] += 1
        progress("Detecting features", done[0] / len(photos))
        return fe, thumb

    with ThreadPoolExecutor(max_workers=_workers()) as ex:
        res = list(ex.map(one, range(len(photos))))
    return [r[0] for r in res], [r[1] for r in res]


def _match_all(
    photos: list[Photo], feats: list[Features], R0: list[FloatArray], f0: float, progress: Progress
) -> tuple[Matches, int, int]:
    w, h = photos[0].width, photos[0].height
    pairs = candidate_pairs(R0, f0, w, h)
    done = [0]

    def one(item: tuple[int, int, float]):
        a, b, _ = item
        r = match_pair(feats[a], feats[b], R0[a], R0[b], f0, w, h, guide_px=0.16 * w)
        done[0] += 1
        progress("Matching photos", done[0] / max(1, len(pairs)))
        return a, b, r

    with ThreadPoolExecutor(max_workers=_workers()) as ex:
        results = list(ex.map(one, pairs))

    parts = []
    for a, b, r in results:
        if r is None:
            continue
        pa, pb = r
        ta, tb = photos[a].time, photos[b].time
        if ta is not None and tb is not None and abs(ta - tb) > CLOUD_TIME_GAP_S:
            # clouds drift: only trust sky matches between photos taken seconds apart
            d = pixel_to_cam(pa[:, 0], pa[:, 1], f0, w / 2, h / 2) @ R0[a].T
            keep = d[:, 2] < math.sin(-1.0 * DEG)
            pa, pb = pa[keep], pb[keep]
        if len(pa) < 10:
            continue
        if len(pa) > MAX_MATCHES_PER_PAIR:  # so that dense pairs don't dominate
            sel = np.random.default_rng(a * 1000 + b).choice(len(pa), MAX_MATCHES_PER_PAIR, replace=False)
            pa, pb = pa[sel], pb[sel]
        parts.append((a, b, pa, pb))
    return Matches.concat(parts), len(pairs), len(parts)


def align(
    photos: list[Photo],
    use_parallax: bool | str = "auto",
    progress: Progress | None = None,
    log: Log = print,
    solve: bool = True,
) -> tuple[Alignment, dict[str, Any]]:
    """Solve the orientation (and optionally drift) of every photo.

    Stages:
      1. rotation + lens only, loose robust scale; drop gross outliers;
      2. rotation-only vs. rotation + drift + ground plane; keep the drift model if it reduces
         the median error by at least 15 % (``use_parallax="auto"``);
      3. prune at 3.5x the median error and polish with a tight robust scale.

    ``solve=False`` skips the bundle adjustment and keeps the raw gimbal angles (for comparisons).

    Returns the alignment and a dict with thumbnails (for exposure estimation) and inlier matches.
    """
    t0 = time.time()
    prog: Progress = progress or (lambda _s, _f: None)
    n = len(photos)
    w, h = photos[0].width, photos[0].height
    f0 = default_focal_px(photos[0])
    R0 = [p.rotation() for p in photos]

    feats, thumbs = _detect_all(photos, prog)
    counts = np.array([len(fe.xy) for fe in feats])
    log(
        f"features: {n} photos, {counts.min()}-{counts.max()} per photo (median {np.median(counts):.0f}) "
        f"({time.time() - t0:.1f}s)"
    )
    matches, n_pairs, n_matched = _match_all(photos, feats, R0, f0, prog)
    log(f"pairs: {n_pairs} candidates, {n_matched} matched, {matches.count:,} matches ({time.time() - t0:.1f}s)")

    warnings: list[str] = []
    plane_dist_m = max(5.0, photos[0].rel_alt or 50.0)
    if matches.count < 30 or not solve:
        if solve:
            warnings.append("Very few matching features were found; the gimbal angles are used as they are.")
        al = Alignment(
            R0,
            np.zeros((n, 3)),
            NOMINAL_GROUND,
            False,
            f0,
            w / 2,
            h / 2,
            0.0,
            0.0,
            w,
            h,
            stats={"matches": matches.count},
            warnings=warnings,
        )
        return al, {"thumbs": thumbs, "matches": matches}

    c_prior, c_sigma = drift_prior(photos, plane_dist_m)

    def problem(m: Matches, parallax: bool, robust_px: float) -> BundleProblem:
        return BundleProblem(
            m, n, R0, f0, w, h, use_parallax=parallax, robust_px=robust_px, c_prior=c_prior, c_sigma=c_sigma
        )

    # stage 1
    prog("Aligning photos", 0.1)
    p1 = problem(matches, False, 6.0)
    x, _ = levenberg_marquardt(p1, p1.x0())
    err = p1.match_errors(x)
    log(f"stage 1 (rotation): median {np.median(err):.2f}px rms {np.sqrt(np.mean(err**2)):.2f}px")
    m2 = matches.subset(err < max(25.0, 4 * np.median(err)))

    # stage 2
    p2 = problem(m2, False, 2.0)
    x_rot, _ = levenberg_marquardt(p2, x)
    e_rot = p2.match_errors(x_rot)
    best_x, best_p, best_err = x_rot, p2, e_rot
    if use_parallax is True or use_parallax == "auto":
        prog("Aligning photos", 0.5)
        p3 = problem(m2, True, 2.0)
        x3 = p3.x0()
        x3[: p3.nr + 4] = x_rot[: p2.nr + 4]
        x3, _ = levenberg_marquardt(p3, x3, max_iter=60)
        e_par = p3.match_errors(x3)
        log(f"stage 2: rotation-only median {np.median(e_rot):.2f}px | drift + ground {np.median(e_par):.2f}px")
        if use_parallax is True or np.median(e_par) < 0.85 * np.median(e_rot):
            best_x, best_p, best_err = x3, p3, e_par

    # stage 3
    prog("Aligning photos", 0.8)
    m3 = m2.subset(best_err < max(3.0, 3.5 * float(np.median(best_err))))
    p4 = problem(m3, best_p.use_parallax, 1.5)
    x4, report = levenberg_marquardt(p4, best_x, max_iter=60)
    e4 = p4.match_errors(x4)
    R, f, k1, k2, C, Hd = p4.unpack(x4)
    drift_m = C * plane_dist_m
    log(
        f"final: median {np.median(e4):.2f}px rms {np.sqrt(np.mean(e4**2)):.2f}px f={f:.1f} k1={k1:.4f} "
        f"k2={k2:.4f} parallax={p4.use_parallax} drift_max={np.abs(drift_m).max():.2f}m "
        f"({time.time() - t0:.1f}s)"
    )

    per_image = np.zeros(n, int)
    np.add.at(per_image, m3.i, 1)
    np.add.at(per_image, m3.j, 1)
    corr = [math.degrees(np.linalg.norm(so3_log(R0[k].T @ R[k]))) for k in range(n)]
    for k in range(n):
        if per_image[k] >= 25:
            continue
        if corr[k] > 4.0:  # well beyond typical gimbal error: the few matches may be wrong
            warnings.append(
                f"{photos[k].name} has few matching features ({per_image[k]}) and was moved {corr[k]:.1f} deg "
                "from its gimbal angles; check that part of the panorama."
            )
        else:
            warnings.append(
                f"{photos[k].name} has few matching features ({per_image[k]}); its placement leans on the gimbal "
                "angles."
            )
    level, tilt_deg = levelling(R0, R)
    if tilt_deg > 0.05:
        log(f"levelled the horizon by {tilt_deg:.2f} deg")

    al = Alignment(
        rotations=[R[k] for k in range(n)],
        centers=C,
        plane_dist=float(Hd),
        use_parallax=p4.use_parallax,
        f=float(f),
        cx=w / 2,
        cy=h / 2,
        k1=k1,
        k2=k2,
        width=w,
        height=h,
        stats={
            "matches": m3.count,
            "pairs": n_matched,
            "median_px": float(np.median(e4)),
            "rms_px": float(np.sqrt(np.mean(e4**2))),
            "per_image": per_image.tolist(),
            "max_correction_deg": float(max(corr)),
            "max_drift_m": float(np.abs(drift_m).max()),
            "level_correction_deg": tilt_deg,
            "lm_iterations": report.iterations,
            "seconds": round(time.time() - t0, 2),
        },
        warnings=warnings,
        level=level,
    )
    return al, {"thumbs": thumbs, "matches": m3}
