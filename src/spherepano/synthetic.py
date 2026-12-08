"""A synthetic sphere-panorama shoot with known ground truth, for tests and the demo.

The "scene" is a function of viewing direction only (a pure-rotation world): a sky-to-ground
gradient, a patchwork of coloured regions with sharp edges (good corners for SIFT) and some fine
texture, all built from 3D plane waves so it is continuous everywhere on the sphere. Views are rendered
analytically from that function, so neither the views nor the ground-truth equirect involve any
resampling. Each view is written as a JPEG with drone-style XMP (gimbal yaw/pitch/roll with
realistic noise) and EXIF exposure, exactly like a real photo set.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import FloatArray, angle_between, lonlat_to_dir, pixel_to_cam, rot_from_ypr, so3_exp, so3_log
from .output import encode_jpeg
from .photometric import linear_to_srgb, srgb_to_linear

# yaw count per pitch row, similar to a drone's sphere-panorama pattern
DEFAULT_ROWS: tuple[tuple[float, int], ...] = ((20.0, 8), (-20.0, 8), (-55.0, 6), (-90.0, 1))


@dataclass
class Scene:
    seed: int = 1
    waves: list[tuple[FloatArray, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.palette = srgb_to_linear(rng.uniform(0.15, 0.95, size=(24, 3)).astype(np.float32))

        def wave_set(count: int, kmin: float, kmax: float) -> list[tuple[FloatArray, float, float]]:
            dirs = rng.normal(size=(count, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            mags = np.exp(rng.uniform(math.log(kmin), math.log(kmax), count))
            phases = rng.uniform(0, 2 * math.pi, count)
            amps = rng.uniform(0.5, 1.0, count)
            return [(dirs[i] * mags[i], phases[i], amps[i]) for i in range(count)]

        self.cells_a = wave_set(14, 3.0, 14.0)
        self.cells_b = wave_set(14, 4.0, 18.0)
        self.detail = wave_set(24, 30.0, 90.0)

    @staticmethod
    def _field(d: FloatArray, waves: list[tuple[FloatArray, float, float]]) -> FloatArray:
        """Sum of 3D plane waves evaluated on the sphere, normalised to unit RMS."""
        K = np.stack([k for k, _, _ in waves], axis=1).astype(np.float32)
        ph = np.array([p for _, p, _ in waves], np.float32)
        amp = np.array([a for _, _, a in waves], np.float32)
        flat = d.reshape(-1, 3).astype(np.float32)
        out = np.sin(flat @ K + ph) @ amp
        return (out / math.sqrt(float((amp**2).sum()) / 2)).reshape(d.shape[:-1])

    def radiance(self, d: FloatArray) -> np.ndarray:
        """Linear BGR radiance (..., 3) for unit directions (..., 3)."""
        z = d[..., 2]
        # ground: a patchwork of coloured fields with sharp edges and fine texture
        a = self._field(d, self.cells_a)
        b = self._field(d, self.cells_b)
        fine = self._field(d, self.detail)
        ia = np.clip(np.floor((a + 2.0) * 1.5), 0, 5).astype(int)
        ib = np.clip(np.floor((b + 2.0) * 1.0), 0, 3).astype(int)
        detail = 1.0 + 0.18 * fine
        ground = self.palette[ia * 4 + ib] * (0.55 * detail)[..., None]
        # sky: blue gradient with soft clouds (texture the matcher can use near the horizon)
        t = np.clip(z, 0, 1)[..., None]
        blue = (1 - t) * np.array([0.80, 0.55, 0.35], np.float32) + t * np.array([0.55, 0.20, 0.06], np.float32)
        cloud = np.clip((b + 0.4 * fine - 0.3) * 1.6, 0, 1)
        sky = blue * (1 - cloud[..., None]) + 0.95 * cloud[..., None]
        s = np.clip((z + 0.01) / 0.04, 0, 1)[..., None]
        s = s * s * (3 - 2 * s)
        return (ground * (1 - s) + sky * s).astype(np.float32)

    def equirect(self, W: int, center_lon: float = 0.0, supersample: int = 2) -> np.ndarray:
        """Ground-truth equirect (linear BGR), box-filtered over ``supersample**2`` samples per pixel."""
        H, s = W // 2, supersample
        lon = (np.arange(W * s) + 0.5) / (W * s) * 2 * math.pi - math.pi + center_lon
        lat = math.pi / 2 - (np.arange(H * s) + 0.5) / (H * s) * math.pi
        LON, LAT = np.meshgrid(lon, lat)
        img = self.radiance(lonlat_to_dir(LON, LAT))
        return img.reshape(H, s, W, s, 3).mean(axis=(1, 3))


@dataclass
class Shot:
    yaw: float
    pitch: float
    roll: float
    R_true: FloatArray
    exposure_stops: float


def plan_shots(
    rows: tuple[tuple[float, int], ...] = DEFAULT_ROWS,
    seed: int = 2,
    tilt_noise_deg: float = 0.6,
    yaw_noise_deg: float = 2.5,
    exposure_range: float = 0.6,
) -> list[Shot]:
    """Nominal gimbal angles plus a perturbed true orientation and an auto-exposure offset per shot."""
    rng = np.random.default_rng(seed)
    shots = []
    for pitch, count in rows:
        for i in range(count):
            yaw = (360.0 / count) * i - 180.0
            R_nom = rot_from_ypr(yaw, pitch, 0.0)
            # perturb in the camera frame: x/y = tilt-ish, z = roll; then add a world yaw error
            dw_cam = np.radians(rng.normal(0, tilt_noise_deg, 3))
            dyaw = math.radians(rng.normal(0, yaw_noise_deg))
            R_true = so3_exp(np.array([0.0, 0.0, dyaw])) @ R_nom @ so3_exp(dw_cam)
            shots.append(Shot(yaw, pitch, 0.0, R_true, float(rng.uniform(-exposure_range, exposure_range))))
    return shots


def render_view(
    scene: Scene, R: FloatArray, width: int, height: int, hfov_deg: float, gain: float = 1.0, supersample: int = 2
) -> np.ndarray:
    """8-bit sRGB BGR image of the scene through a pinhole camera with rotation R (camera -> world)."""
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    s = supersample
    us = (np.arange(width * s) + 0.5) / s - 0.5
    vs = (np.arange(height * s) + 0.5) / s - 0.5
    U, V = np.meshgrid(us, vs)
    d = pixel_to_cam(U, V, f, width / 2, height / 2) @ R.T
    lin = scene.radiance(d) * gain
    lin = lin.reshape(height, s, width, s, 3).mean(axis=(1, 3))  # box-filter anti-aliasing
    return np.clip(linear_to_srgb(lin) * 255 + 0.5, 0, 255).astype(np.uint8)


def _xmp(shot: Shot, rel_alt: float) -> bytes:
    return f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/"
    drone-dji:GimbalYawDegree="{shot.yaw:+.2f}"
    drone-dji:GimbalPitchDegree="{shot.pitch:+.2f}"
    drone-dji:GimbalRollDegree="{shot.roll:+.2f}"
    drone-dji:RelativeAltitude="{rel_alt:+.3f}"/>
 </rdf:RDF>
</x:xmpmeta>""".encode()


def _exif(index: int, exposure_stops: float, width: int, height: int, hfov_deg: float) -> bytes:
    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational

    ex = Image.Exif()
    ex[0x0110] = "Synthetic Camera"
    t = f"2026:01:01 12:00:{2 * index:02d}"
    ex[0x0132] = t
    exposure_time = (1 / 500) * 2**exposure_stops
    f35 = (math.hypot(36, 24) / 2) / math.tan(math.radians(hfov_deg) / 2) * width / math.hypot(width, height)
    ex[0x8769] = {
        0x9003: t,
        0x829A: IFDRational(round(exposure_time * 1e6), 1_000_000),
        0x8827: 100,
        0x829D: IFDRational(28, 10),
        0xA405: round(f35),
    }
    return ex.tobytes()


def write_shoot(
    out_dir: str,
    width: int = 480,
    height: int = 360,
    hfov_deg: float = 72.0,
    seed: int = 1,
    rows: tuple[tuple[float, int], ...] = DEFAULT_ROWS,
) -> tuple[Scene, list[Shot], list[str]]:
    """Render and save a synthetic shoot. Returns (scene, shots, file paths)."""
    os.makedirs(out_dir, exist_ok=True)
    scene = Scene(seed=seed)
    shots = plan_shots(rows, seed=seed + 1)
    paths = []
    for i, shot in enumerate(shots):
        # each frame gets its own exposure, recorded in EXIF like a camera on auto exposure
        img = render_view(scene, shot.R_true, width, height, hfov_deg, gain=2**shot.exposure_stops)
        data = encode_jpeg(img, 95, xmp=_xmp(shot, 50.0), exif=_exif(i, shot.exposure_stops, width, height, hfov_deg))
        p = os.path.join(out_dir, f"SYN_{i + 1:04d}.JPG")
        with open(p, "wb") as fh:
            fh.write(data)
        paths.append(p)
    return scene, shots, paths


def save_linear(path: str, lin: np.ndarray) -> None:
    cv2.imwrite(path, np.clip(linear_to_srgb(lin) * 255 + 0.5, 0, 255).astype(np.uint8))


@dataclass
class RotationAccuracy:
    global_offset_deg: float  # rigid rotation of the whole solution vs. truth (gauge, not an error)
    median_deg: float  # per-photo error after removing the global offset
    max_deg: float
    prior_median_deg: float  # the same measure for the raw gimbal angles, for comparison


def rotation_accuracy(solved: list[FloatArray], level: FloatArray, shots: list[Shot]) -> RotationAccuracy:
    """Compare solved camera rotations with the ground truth, up to one global rotation."""

    def errors(rots: list[FloatArray]) -> tuple[float, FloatArray]:
        offsets = np.array([so3_log(R @ s.R_true.T) for R, s in zip(rots, shots, strict=True)])
        G = so3_exp(np.median(offsets, axis=0))
        errs = np.array([angle_between(G @ s.R_true, R) for R, s in zip(rots, shots, strict=True)])
        return math.degrees(float(np.linalg.norm(so3_log(G)))), np.degrees(errs)

    leveled = [np.asarray(level) @ R for R in solved]
    offset, errs = errors(leveled)
    _, prior = errors([rot_from_ypr(s.yaw, s.pitch, s.roll) for s in shots])
    return RotationAccuracy(offset, float(np.median(errs)), float(errs.max()), float(np.median(prior)))
