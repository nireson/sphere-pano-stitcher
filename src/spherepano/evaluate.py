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


def truth_u8(scene: synthetic.Scene, width: int, frame: np.ndarray, opt: Options) -> np.ndarray:
    """The scene rendered directly as an equirect in the solution's frame, tone-mapped like the output."""
    lin = scene.equirect(width, frame=frame)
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
