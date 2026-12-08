"""Feature detection (RootSIFT) and guided pairwise matching with a MAGSAC++ consensus check."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import DEG, FloatArray, cam_to_pixel, pixel_to_cam


@dataclass
class Features:
    xy: FloatArray  # (n, 2) full-resolution pixel coordinates
    desc: np.ndarray  # (n, 128) float32 RootSIFT descriptors


@dataclass
class Matches:
    """All pairwise correspondences of a photo set, flattened."""

    i: np.ndarray  # (m,) index of photo a
    j: np.ndarray  # (m,) index of photo b
    pa: FloatArray  # (m, 2) pixels in a
    pb: FloatArray  # (m, 2) pixels in b

    @property
    def count(self) -> int:
        return int(self.i.size)

    def subset(self, keep: np.ndarray) -> Matches:
        return Matches(self.i[keep], self.j[keep], self.pa[keep], self.pb[keep])

    @staticmethod
    def empty() -> Matches:
        return Matches(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 2)))

    @staticmethod
    def concat(parts: list[tuple[int, int, FloatArray, FloatArray]]) -> Matches:
        if not parts:
            return Matches.empty()
        return Matches(
            np.concatenate([np.full(len(pa), a) for a, _, pa, _ in parts]),
            np.concatenate([np.full(len(pa), b) for _, b, pa, _ in parts]),
            np.concatenate([pa for _, _, pa, _ in parts]),
            np.concatenate([pb for _, _, _, pb in parts]),
        )


def detect(gray: np.ndarray, scale: float = 1.0, nfeatures: int = 9000) -> Features:
    """SIFT on a contrast-equalised image, converted to RootSIFT (Arandjelovic & Zisserman 2012).

    ``scale`` is the size of ``gray`` relative to the full-resolution photo; keypoints are returned
    in full-resolution pixel coordinates.
    """
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    g = clahe.apply(gray)
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.015, edgeThreshold=12)
    kps, desc = sift.detectAndCompute(g, None)
    if desc is None or len(kps) == 0:
        return Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    xy = np.array([k.pt for k in kps], np.float64)
    desc = desc.astype(np.float32)
    desc /= np.abs(desc).sum(1, keepdims=True) + 1e-7  # L1 normalise ...
    desc = np.sqrt(desc)  # ... then square root: Euclidean distance becomes the Hellinger kernel
    xy = (xy + 0.5) / scale - 0.5  # reduced pixel k covers full-res [k*s, (k+1)*s)
    return Features(xy, desc)


def overlap_fraction(Ra: FloatArray, Rb: FloatArray, f: float, w: int, h: int) -> float:
    """Approximate fraction of photo a's frame that photo b also sees (pure rotation, no distortion)."""
    us, vs = np.meshgrid(np.linspace(0.05, 0.95, 9) * w, np.linspace(0.05, 0.95, 7) * h)
    d = pixel_to_cam(us.ravel(), vs.ravel(), f, w / 2, h / 2)
    u, v, ok = cam_to_pixel((d @ Ra.T) @ Rb, f, w / 2, h / 2)
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return float(ok.mean())


def candidate_pairs(
    rots: list[FloatArray], f: float, w: int, h: int, min_overlap: float = 0.04
) -> list[tuple[int, int, float]]:
    """Pairs of photos whose prior orientations overlap enough to be worth matching."""
    pairs = []
    n = len(rots)
    for a in range(n):
        for b in range(a + 1, n):
            if rots[a][:, 2] @ rots[b][:, 2] < math.cos(95 * DEG):
                continue
            o = max(overlap_fraction(rots[a], rots[b], f, w, h), overlap_fraction(rots[b], rots[a], f, w, h))
            if o >= min_overlap:
                pairs.append((a, b, o))
    return pairs


def match_pair(
    fa: Features,
    fb: Features,
    Ra: FloatArray,
    Rb: FloatArray,
    f: float,
    w: int,
    h: int,
    guide_px: float,
    ratio: float = 0.82,
    min_inliers: int = 12,
) -> tuple[FloatArray, FloatArray] | None:
    """Match two photos. Returns inlier pixel pairs (pa, pb) or None.

    1. Exact (brute-force) nearest neighbours with Lowe's ratio test, one-to-one in b. Brute force
       is as fast as FLANN at these descriptor counts and, unlike FLANN's randomised trees, gives
       the same matches on every run.
    2. Guided filter: a match must land within ``guide_px`` of where the gimbal prior predicts.
    3. MAGSAC++ homography consensus (a rotating camera induces a homography between frames).
    """
    if len(fa.xy) < 8 or len(fb.xy) < 8:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(fa.desc, fb.desc, k=2)
    good = [(m[0].queryIdx, m[0].trainIdx) for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < min_inliers:
        return None
    qa, qb = np.array(good).T
    _, first = np.unique(qb, return_index=True)
    qa, qb = qa[first], qb[first]
    pa, pb = fa.xy[qa], fb.xy[qb]

    d = pixel_to_cam(pa[:, 0], pa[:, 1], f, w / 2, h / 2)
    u, v, ok = cam_to_pixel((d @ Ra.T) @ Rb, f, w / 2, h / 2)
    keep = ok & (np.hypot(u - pb[:, 0], v - pb[:, 1]) < guide_px)
    pa, pb = pa[keep], pb[keep]
    if len(pa) < min_inliers:
        return None

    cv2.setRNGSeed(len(pa) * 7919 + 17)  # per-thread RNG: same consensus sample sequence every run
    method = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC
    H, inl = cv2.findHomography(pa, pb, method, ransacReprojThreshold=0.004 * w, maxIters=4000, confidence=0.999)
    if H is None or inl is None:
        return None
    inl = inl.ravel().astype(bool)
    if inl.sum() < min_inliers:
        return None
    return pa[inl], pb[inl]
