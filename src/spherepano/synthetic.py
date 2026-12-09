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
from .photometric import linear_to_srgb

# yaw count per pitch row, similar to a drone's sphere-panorama pattern
DEFAULT_ROWS: tuple[tuple[float, int], ...] = ((20.0, 8), (-20.0, 8), (-55.0, 6), (-90.0, 1))
ALTITUDE_M = 50.0  # height of the synthetic drone above the (flat) ground


# field colours (linear BGR): crops, grass, bare soil, stubble, water-meadow
_EARTH = np.array(
    [
        [0.04, 0.20, 0.06],
        [0.03, 0.28, 0.12],
        [0.05, 0.14, 0.10],
        [0.06, 0.24, 0.32],
        [0.10, 0.30, 0.40],
        [0.04, 0.10, 0.20],
        [0.16, 0.36, 0.40],
        [0.06, 0.34, 0.22],
    ],
    np.float32,
)


HORIZON_HAZE = np.array([0.55, 0.45, 0.38], np.float32)  # linear BGR of the distant haze at the horizon


def _hash2(i: np.ndarray, j: np.ndarray, salt: float) -> np.ndarray:
    """Deterministic pseudo-random value in [0, 1) per integer cell (i, j)."""
    x = np.sin(i * 127.1 + j * 311.7 + salt * 74.7) * 43758.5453
    return (x - np.floor(x)).astype(np.float32)


def _band(dist: np.ndarray, half_width: float, soft: np.ndarray) -> np.ndarray:
    """1 inside a line of the given half width, 0 outside, with an anti-aliased edge of width ``soft``."""
    return np.clip((half_width - dist) / soft + 0.5, 0.0, 1.0)


@dataclass
class Scene:
    """Radiance of a synthetic world: sky at infinity, ground on a plane one unit below the drone.

    With every camera at the panorama centre (the default) the world is a pure function of the
    viewing direction. Passing ``centers`` to :meth:`radiance` moves the camera: ground rays are
    then intersected with the plane, which produces real parallax on the ground and none in the
    sky, exactly like a drone drifting a few decimetres between shots.
    """

    seed: int = 1
    waves: list[tuple[FloatArray, float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        jitter = rng.uniform(0.8, 1.2, size=(24, 1)).astype(np.float32)
        self.palette = _EARTH[rng.integers(0, len(_EARTH), 24)] * jitter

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
        self.road_angle = float(rng.uniform(0, math.pi / 2))
        self.road_offset = rng.uniform(0, 1, 2)

    @staticmethod
    def _field(d: FloatArray, waves: list[tuple[FloatArray, float, float]]) -> FloatArray:
        """Sum of 3D plane waves evaluated on the sphere, normalised to unit RMS."""
        K = np.stack([k for k, _, _ in waves], axis=1).astype(np.float32)
        ph = np.array([p for _, p, _ in waves], np.float32)
        amp = np.array([a for _, _, a in waves], np.float32)
        flat = d.reshape(-1, 3).astype(np.float32)
        out = np.sin(flat @ K + ph) @ amp
        return (out / math.sqrt(float((amp**2).sum()) / 2)).reshape(d.shape[:-1])

    def _ground(self, g: FloatArray) -> np.ndarray:
        """Ground colour for unit directions ``g`` from the panorama centre to points on the plane."""
        a = self._field(g, self.cells_a)
        b = self._field(g, self.cells_b)
        fine = self._field(g, self.detail)
        ia = np.clip(np.floor((a + 2.0) * 1.5), 0, 5).astype(int)
        ib = np.clip(np.floor((b + 2.0) * 1.0), 0, 3).astype(int)
        col = self.palette[ia * 4 + ib] * (1.0 + 0.22 * fine)[..., None]

        # man-made structure on the plane z = -1: a road grid, one curved road and buildings.
        # Straight lines are what make a misaligned or doubled stitch obvious.
        gz = np.minimum(g[..., 2], -1e-3)
        X, Y = g[..., 0] / -gz, g[..., 1] / -gz
        r = np.hypot(X, Y)
        soft = 0.004 * (1.0 + r * r)  # about one pixel's footprint on the ground, growing with distance
        ca, sa = math.cos(self.road_angle), math.sin(self.road_angle)
        u = (X * ca + Y * sa) / 0.9 + self.road_offset[0]
        v = (-X * sa + Y * ca) / 1.3 + self.road_offset[1]
        du = np.abs(u - np.round(u)) * 0.9
        dv = np.abs(v - np.round(v)) * 1.3
        curve = np.abs(Y - 0.55 * np.sin(1.3 * X + 0.4) - 0.35)
        road = np.maximum(np.maximum(_band(du, 0.022, soft), _band(dv, 0.016, soft)), _band(curve, 0.02, soft))
        verge = np.maximum(_band(du, 0.034, soft), _band(dv, 0.026, soft)) * (1 - road)
        # buildings: some blocks hold a rectangular roof with a shadow to one side
        bi, bj = np.floor(u), np.floor(v)
        fu, fv = (u - bi) * 0.9, (v - bj) * 1.3  # metres-like offsets inside the block
        has = _hash2(bi, bj, 1.0) < 0.6
        cu = 0.25 + 0.4 * _hash2(bi, bj, 2.0)
        cv_ = 0.3 + 0.7 * _hash2(bi, bj, 3.0)
        hw, hh = 0.07 + 0.09 * _hash2(bi, bj, 4.0), 0.06 + 0.12 * _hash2(bi, bj, 5.0)
        roof = has * _band(np.maximum(np.abs(fu - cu) - hw, np.abs(fv - cv_) - hh), 0.0, soft)
        shadow = has * _band(np.maximum(np.abs(fu - cu - 0.035) - hw, np.abs(fv - cv_ + 0.03) - hh), 0.0, soft)
        roof_col = np.where(
            (_hash2(bi, bj, 6.0) < 0.5)[..., None],
            np.array([0.10, 0.14, 0.42], np.float32),  # terracotta
            np.array([0.36, 0.36, 0.34], np.float32),  # grey metal
        )
        detail = np.clip(1.0 - np.maximum(r - 6.0, 0) / 14.0, 0, 1)[..., None]  # fade far structure
        col = col * (1 - 0.65 * shadow[..., None] * detail)
        col = col * (1 - verge[..., None] * detail) + np.float32(0.20) * verge[..., None] * detail
        col = col * (1 - road[..., None] * detail) + np.float32(0.07) * road[..., None] * detail
        col = col * (1 - roof[..., None] * detail) + roof_col * (roof[..., None] * detail)
        # aerial perspective: distant ground fades into a pale haze
        haze = 0.7 * (1.0 - np.exp(-np.maximum(r - 3.0, 0) / 25.0))
        return col * (1 - haze[..., None]) + HORIZON_HAZE * haze[..., None]

    def radiance(self, d: FloatArray, centers: FloatArray | None = None, cloud_shift: float = 0.0) -> np.ndarray:
        """Linear BGR radiance (..., 3) for unit directions (..., 3), seen from ``centers`` (..., 3)
        in units of the height above the ground (default: the panorama centre).

        ``cloud_shift`` (radians) turns the cloud layer about the vertical, for shoots where the
        clouds move between frames."""
        z = d[..., 2]
        g = d
        if centers is not None:
            c = np.broadcast_to(np.asarray(centers, np.float32), d.shape)
            dz = np.minimum(z, -1e-3)[..., None]
            p = c + d * ((-1.0 - c[..., 2:3]) / dz)  # ray hits the plane z = -1
            g = np.where((z < 0)[..., None], p / np.linalg.norm(p, axis=-1, keepdims=True), d)
        ground = self._ground(g)
        # sky: blue gradient with soft clouds (texture the matcher can use near the horizon)
        dc = d
        if cloud_shift:
            c, sn = math.cos(cloud_shift), math.sin(cloud_shift)
            dc = d @ np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1]], np.float32)
        b = self._field(dc, self.cells_b)
        fine = self._field(dc, self.detail)
        t = np.clip(z, 0, 1)[..., None]
        blue = (1 - t) * np.array([0.80, 0.55, 0.35], np.float32) + t * np.array([0.55, 0.20, 0.06], np.float32)
        cloud = np.clip((b + 0.4 * fine - 0.3) * 1.6, 0, 1)
        low = np.clip(z / 0.05, 0, 1)  # clouds thin out over the last ~3 deg above the horizon ...
        cloud = cloud * (low * low * (3 - 2 * low))
        sky = blue * (1 - cloud[..., None]) + 0.92 * cloud[..., None]
        hz = np.clip(1 - z / 0.08, 0, 1)[..., None] ** 2  # ... into the same haze the distant ground fades to
        sky = sky * (1 - 0.7 * hz) + HORIZON_HAZE * (0.7 * hz)
        s = np.clip((z + 0.01) / 0.04, 0, 1)[..., None]
        s = s * s * (3 - 2 * s)
        return (ground * (1 - s) + sky * s).astype(np.float32)

    def equirect(
        self,
        W: int,
        center_lon: float = 0.0,
        supersample: int = 2,
        frame: FloatArray | None = None,
        cloud_shift: float = 0.0,
    ) -> np.ndarray:
        """Ground-truth equirect (linear BGR) seen from the panorama centre, box-filtered over
        ``supersample**2`` samples per pixel. Rendered in strips to bound memory.

        ``frame`` (3x3) is the rotation from scene to output coordinates, e.g. the global offset
        of a solved alignment, so the truth lines up pixel for pixel with a stitched result.
        ``cloud_shift`` renders the sky as it was at one moment of a moving-cloud shoot."""
        H, s = W // 2, supersample
        lon = (np.arange(W * s) + 0.5) / (W * s) * 2 * math.pi - math.pi + center_lon
        out = np.empty((H, W, 3), np.float32)
        step = max(1, 2**20 // (W * s * s))
        for y0 in range(0, H, step):
            y1 = min(H, y0 + step)
            lat = math.pi / 2 - (np.arange(y0 * s, y1 * s) + 0.5) / (H * s) * math.pi
            LON, LAT = np.meshgrid(lon, lat)
            d = lonlat_to_dir(LON, LAT)
            img = self.radiance(d if frame is None else d @ np.asarray(frame, np.float64), cloud_shift=cloud_shift)
            out[y0:y1] = img.reshape(y1 - y0, s, W, s, 3).mean(axis=(1, 3))
        return out


@dataclass
class Shot:
    yaw: float
    pitch: float
    roll: float
    R_true: FloatArray
    exposure_stops: float
    offset_m: FloatArray = field(default_factory=lambda: np.zeros(3))  # camera drift from the mean position


def plan_shots(
    rows: tuple[tuple[float, int], ...] = DEFAULT_ROWS,
    seed: int = 2,
    tilt_noise_deg: float = 0.6,
    yaw_noise_deg: float = 2.5,
    exposure_range: float = 0.6,
    drift_m: float = 0.0,
) -> list[Shot]:
    """Nominal gimbal angles plus a perturbed true orientation and an auto-exposure offset per shot.

    ``drift_m`` > 0 also moves the camera between shots: a smooth random walk (a drone holding
    position in gusty wind) scaled so the largest horizontal offset from the mean is ``drift_m``.
    """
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
    if drift_m > 0:
        walk = np.cumsum(np.random.default_rng(seed + 100).normal(0, 1, (len(shots), 3)), axis=0)
        walk -= walk.mean(axis=0)
        walk[:, 2] *= 0.3  # barometric hold keeps height steadier than position
        walk *= drift_m / np.abs(walk[:, :2]).max()
        for sh, off in zip(shots, walk, strict=True):
            sh.offset_m = off
    return shots


def render_view(
    scene: Scene,
    R: FloatArray,
    width: int,
    height: int,
    hfov_deg: float,
    gain: float = 1.0,
    supersample: int = 2,
    center: FloatArray | None = None,
    cloud_shift: float = 0.0,
) -> np.ndarray:
    """8-bit sRGB BGR image of the scene through a pinhole camera with rotation R (camera -> world),
    optionally displaced by ``center`` (units of the height above the ground)."""
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    s = supersample
    us = (np.arange(width * s) + 0.5) / s - 0.5
    out = np.empty((height, width, 3), np.uint8)
    step = max(1, 2**19 // (width * s * s))  # strips of ~0.5 M samples keep a 12 MP render under ~1 GB
    for y0 in range(0, height, step):
        y1 = min(height, y0 + step)
        vs = (np.arange(y0 * s, y1 * s) + 0.5) / s - 0.5
        U, V = np.meshgrid(us, vs)
        d = pixel_to_cam(U, V, f, width / 2, height / 2) @ R.T
        lin = scene.radiance(d, center, cloud_shift) * gain
        lin = lin.reshape(y1 - y0, s, width, s, 3).mean(axis=(1, 3))  # box-filter anti-aliasing
        out[y0:y1] = np.clip(linear_to_srgb(lin) * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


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
    drift_m: float = 0.0,
    altitude_m: float = ALTITUDE_M,
    cloud_drift_deg: float = 0.0,
) -> tuple[Scene, list[Shot], list[str]]:
    """Render and save a synthetic shoot. Returns (scene, shots, file paths).

    With ``drift_m`` > 0 the camera moves between shots (see :func:`plan_shots`), the ground is a
    plane ``altitude_m`` below, and each frame's XMP altitude carries the vertical drift plus
    barometer noise, as a real drone's would. ``cloud_drift_deg`` moves the clouds steadily
    across the sky during the shoot, by that many degrees from the first frame to the last.
    """
    os.makedirs(out_dir, exist_ok=True)
    scene = Scene(seed=seed)
    shots = plan_shots(rows, seed=seed + 1, drift_m=drift_m)
    baro = np.random.default_rng(seed + 7).normal(0, 0.1, len(shots)) if drift_m > 0 else np.zeros(len(shots))
    paths = []
    for i, shot in enumerate(shots):
        # each frame gets its own exposure, recorded in EXIF like a camera on auto exposure
        c = shot.offset_m / altitude_m if drift_m > 0 else None
        shift = math.radians(cloud_drift_deg) * (i / max(1, len(shots) - 1) - 0.5)
        img = render_view(
            scene, shot.R_true, width, height, hfov_deg, gain=2**shot.exposure_stops, center=c, cloud_shift=shift
        )
        alt = altitude_m + float(shot.offset_m[2]) + float(baro[i])
        data = encode_jpeg(img, 95, xmp=_xmp(shot, alt), exif=_exif(i, shot.exposure_stops, width, height, hfov_deg))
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
    frame: FloatArray  # that rotation as a matrix (scene -> solution), for Scene.equirect(frame=...)
    median_deg: float  # per-photo error after removing the global offset
    max_deg: float
    prior_median_deg: float  # the same measure for the raw gimbal angles, for comparison


def gauge_fixed_errors(rots: list[FloatArray], shots: list[Shot]) -> tuple[FloatArray, FloatArray]:
    """(global rotation G, per-photo error in degrees) of ``rots`` against the true poses, up to one global rotation."""
    offsets = np.array([so3_log(R @ s.R_true.T) for R, s in zip(rots, shots, strict=True)])
    G = so3_exp(np.median(offsets, axis=0))
    for _ in range(3):  # refine: mean offset of the photos after removing G (robust start)
        G = so3_exp(np.mean([so3_log(R @ s.R_true.T @ G.T) for R, s in zip(rots, shots, strict=True)], 0)) @ G
    errs = np.array([angle_between(G @ s.R_true, R) for R, s in zip(rots, shots, strict=True)])
    return G, np.degrees(errs)


def rotation_accuracy(solved: list[FloatArray], level: FloatArray, shots: list[Shot]) -> RotationAccuracy:
    """Compare solved camera rotations with the ground truth, up to one global rotation."""

    leveled = [np.asarray(level) @ R for R in solved]
    G, errs = gauge_fixed_errors(leveled, shots)
    _, prior = gauge_fixed_errors([rot_from_ypr(s.yaw, s.pitch, s.roll) for s in shots], shots)
    offset = math.degrees(float(np.linalg.norm(so3_log(G))))
    return RotationAccuracy(offset, G, float(np.median(errs)), float(errs.max()), float(np.median(prior)))
