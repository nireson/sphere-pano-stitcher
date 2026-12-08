"""Scoring a stitch of a synthetic shoot against the scene it was rendered from.

Everything here compares like with like: the ground truth is rendered in the solved alignment's
own frame (the whole solution may be rotated a fraction of a degree, which is a gauge freedom and
not an error) and goes through the same tone curve as the stitched output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import synthetic
from .align import Alignment
from .pipeline import Options, tone_to_u8

# latitude bands used for scoring, degrees
GROUND_BELOW = -10.0  # "ground": well below the horizon, where drift parallax shows
PHOTOGRAPHED_BELOW = 40.0  # above this the demo shoot has no photos and the sky is filled in


@dataclass
class Score:
    psnr_photographed: float  # dB over everything below PHOTOGRAPHED_BELOW
    psnr_ground: float  # dB over the ground below GROUND_BELOW
    orientation_median_deg: float
    orientation_max_deg: float
    prior_median_deg: float


def truth_u8(
    scene: synthetic.Scene, width: int, frame: np.ndarray, opt: Options, cloud_shift: float = 0.0
) -> np.ndarray:
    """The scene rendered directly as an equirect in the solution's frame, tone-mapped like the output."""
    lin = scene.equirect(width, frame=frame, cloud_shift=cloud_shift)
    return tone_to_u8(lin, np.ones(lin.shape[:2], np.float32), opt)


def _lat_rows(H: int) -> np.ndarray:
    return 90.0 - (np.arange(H) + 0.5) / H * 180.0


def psnr(a: np.ndarray, b: np.ndarray, rows: np.ndarray) -> float:
    d = a[rows].astype(np.float64) - b[rows].astype(np.float64)
    mse = float(np.mean(d * d))
    return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)


def score(stitched: np.ndarray, truth: np.ndarray, acc: synthetic.RotationAccuracy) -> Score:
    if truth.shape != stitched.shape:
        stitched = cv2.resize(stitched, (truth.shape[1], truth.shape[0]), interpolation=cv2.INTER_AREA)
    lat = _lat_rows(truth.shape[0])
    return Score(
        psnr_photographed=psnr(stitched, truth, lat < PHOTOGRAPHED_BELOW),
        psnr_ground=psnr(stitched, truth, lat < GROUND_BELOW),
        orientation_median_deg=acc.median_deg,
        orientation_max_deg=acc.max_deg,
        prior_median_deg=acc.prior_median_deg,
    )


def drift_error(
    al: Alignment, shots: list[synthetic.Shot], altitude_m: float, frame: np.ndarray
) -> tuple[float, float, int]:
    """(rms error, rms true drift, photos scored) for the recovered horizontal camera positions, in metres.

    Only photos aimed below the horizon are scored: a photo of sky alone sees nothing at a finite
    distance, so its position is unobservable (and doesn't matter for the stitch). The bundle
    adjuster estimates centres relative to the ground-plane distance, so positions are compared
    after scaling by the true altitude, rotating the truth into the solution's frame and removing
    the mean (the gauge).
    """
    sel = np.array([s.pitch < 0 for s in shots])
    true = (np.array([s.offset_m for s in shots]) @ np.asarray(frame).T)[sel, :2]
    true -= true.mean(axis=0)
    C = np.asarray(al.centers, float)
    if not al.use_parallax or not np.any(C):
        est = np.zeros_like(true)
    else:
        est = (C @ np.asarray(al.level).T)[sel, :2] / max(al.plane_dist, 1e-6) * altitude_m
        est -= est.mean(axis=0)
    err = float(np.sqrt(np.mean(np.sum((est - true) ** 2, axis=1))))
    return err, float(np.sqrt(np.mean(np.sum(true**2, axis=1)))), int(sel.sum())


def empty_fraction(img: np.ndarray) -> float:
    """Share of a mosaic with no image in it (near-black, so JPEG noise around zero still counts)."""
    return round(float((img.max(axis=2) < 3).mean()), 3)


def opencv_baseline(paths: list[str], out_path: str) -> dict[str, object]:
    """Stitch the same photos with OpenCV's stock ``cv2.Stitcher`` (PANORAMA mode), for comparison.

    Settings: default spherical warper, graph-cut seams and multi-band blending, wave correction
    off (it assumes a level horizontal sweep). It ignores the gimbal metadata and has no notion of a
    full sphere, so this is a fair picture of what the off-the-shelf tool does with a drone set.
    """
    import time

    imgs = [cv2.imread(p) for p in paths]
    st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    st.setWaveCorrection(False)
    t0 = time.time()
    status, pano = st.stitch(imgs)
    seconds = round(time.time() - t0, 1)
    if status != cv2.Stitcher_OK or pano is None:
        return {"ok": False, "status": int(status), "seconds": seconds}
    cv2.imwrite(out_path, pano, [cv2.IMWRITE_JPEG_QUALITY, 92])
    empty = empty_fraction(cv2.imread(out_path))  # from the saved file, as the README figures measure it
    return {
        "ok": True,
        "seconds": seconds,
        "width": int(pano.shape[1]),
        "height": int(pano.shape[0]),
        "empty_fraction": empty,
        "path": out_path,
    }


def moment_error(stitched: np.ndarray, moments: list[np.ndarray], rows: np.ndarray, window: int = 17) -> np.ndarray:
    """Distance to the nearest moment of a moving-cloud shoot, per pixel (mean absolute 8-bit levels).

    ``moments`` are the truth rendered at the time of each photo. Each ``window`` x ``window``
    neighbourhood is compared with every moment as a whole and keeps the best match. A patch
    taken from one photo matches that photo's moment; a ghost (two cloud positions averaged, or a
    seam through a moving cloud) matches none of them. Judging whole patches rather than single
    pixels stops a doubled edge from matching one moment in one pixel and another next door."""
    a = stitched[rows].astype(np.float32)
    best = np.full(a.shape[:2], np.inf, np.float32)
    for m in moments:
        e = np.abs(a - m[rows].astype(np.float32)).mean(-1)
        if window > 1:
            e = cv2.blur(e, (window, window), borderType=cv2.BORDER_REFLECT)
        best = np.minimum(best, e)
    return best
