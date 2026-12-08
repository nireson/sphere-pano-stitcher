"""Derived shot sets: drone-style photos cut from a real equirectangular panorama.

No public-domain or CC0 set of raw drone sphere frames (the 20-30 JPEGs with DJI gimbal XMP)
exists that I could find. What does exist are CC0 *stitched* drone spheres. This module cuts a
realistic shot set out of one of those, so the whole pipeline can run on real photography and be
scored against the panorama the frames came from.

The frames are **cut from a stitched panorama, not a raw drone capture**. What makes them like a
real set:

* a DJI-style sphere pattern (three rings of eight plus one straight down);
* DJI Mini 3 Pro-like intrinsics: 24 mm-equivalent lens on a 4:3 sensor (82° diagonal field of
  view), with mild barrel distortion and corner vignetting, rendered at 1/3 of the 4032 x 3024
  sensor so no frame claims more detail than the 8192 px source holds;
* gimbal error between the angles written to XMP and the true pointing direction: about 1° of
  tilt/roll and 2.5° of compass yaw (1 sigma), like a real gimbal and magnetometer;
* auto exposure: each frame gets its own exposure (±0.5 stop), recorded in EXIF, plus a small
  white-balance wobble, clipped highlights, sensor noise and JPEG compression.

Optionally, the camera drifts between shots. A single panorama has one centre of projection and no
depth, so drift is simulated with a **flat-ground approximation**: rays below the horizon are
intersected with a horizontal plane at the stated altitude, rays above it are left at infinity.
Hills are therefore treated as if they were flat; the stitcher's own drift model makes the same
assumption, so this test flatters it.

Everything is seeded: the same source, seed and settings give the same frames, byte for byte.
The true pose, exposure and drift of every frame go to ``truth.json`` next to the frames.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .geometry import FloatArray, dir_to_lonlat, lonlat_to_dir, pixel_to_cam, rot_from_ypr, so3_exp
from .output import encode_jpeg
from .photometric import linear_to_srgb, u8_to_linear

# yaw count per gimbal pitch: DJI's Sphere mode shoots rings like these plus a nadir frame. DJI does
# not publish the exact firmware angles, so these are chosen for ~25 % overlap with this lens.
DJI_ROWS: tuple[tuple[float, int], ...] = ((10.0, 8), (-25.0, 8), (-60.0, 8), (-90.0, 1))


@dataclass(frozen=True)
class Camera:
    """A drone camera model used to cut frames. ``width`` x ``height`` is the full sensor."""

    name: str = "DJI Mini 3 Pro-like (FC3582: 1/1.3-inch, 6.7 mm, 24 mm equiv., f/1.7)"
    width: int = 4032
    height: int = 3024
    focal_mm: float = 6.7
    focal35: float = 24.0
    fnumber: float = 1.7
    k1: float = -0.012  # mild residual barrel distortion after the camera's own correction
    k2: float = 0.0
    vignette: float = -0.22  # log-brightness at the corner (r = 1): about -0.3 stop

    def focal_px(self, width: int) -> float:
        """Focal length in pixels for a frame ``width`` px wide (the 35 mm equivalent rule)."""
        h = round(width * self.height / self.width)
        return self.focal35 * math.hypot(width, h) / math.hypot(36, 24)


MINI3PRO = Camera()


@dataclass
class DerivedShot:
    name: str
    yaw: float  # gimbal angles written to XMP (nominal; what the drone *thinks* it did)
    pitch: float
    roll: float
    R_true: FloatArray  # true camera -> world rotation, in the source panorama's frame
    exposure_stops: float
    wb: tuple[float, float, float]  # white-balance multipliers (B, G, R)
    offset_m: FloatArray = field(default_factory=lambda: np.zeros(3))


@dataclass
class DeriveSettings:
    photo_width: int = 1344  # the 4032 px sensor / 3
    seed: int = 7
    rows: tuple[tuple[float, int], ...] = DJI_ROWS
    tilt_noise_deg: float = 1.0  # per axis, camera frame (pitch/roll and a little yaw)
    yaw_noise_deg: float = 2.5  # compass heading error, world frame
    exposure_range: float = 0.5  # stops, uniform +-
    wb_range: float = 0.015  # +- per channel
    noise_sigma: float = 1.2  # 8-bit levels, after the tone curve
    jpeg_quality: int = 92
    drift_m: float = 0.0  # largest horizontal drift from the mean position (flat-ground approx.)
    altitude_m: float = 100.0  # height above the assumed flat ground, for the drift warp and XMP
    supersample: int = 2
    camera: Camera = MINI3PRO

    def to_json(self) -> dict[str, object]:
        d = asdict(self)
        d["rows"] = [list(r) for r in self.rows]
        return d


# ------------------------------------------------------------------------------------------
# Source panorama


@dataclass
class Source:
    """An equirectangular panorama in 8-bit sRGB BGR, padded for wrap-around sampling."""

    img: np.ndarray  # (H, W, 3) uint8
    title: str = ""

    def __post_init__(self) -> None:
        h, w = self.img.shape[:2]
        if abs(w - 2 * h) > 2:
            raise ValueError(f"{w} x {h} is not a 2:1 equirectangular panorama")
        self.W, self.H = w, h
        # two columns of wrap at each side, one replicated row at the poles: bilinear sampling then
        # never crosses +-180 deg or the poles in the wrong direction
        p = 2
        wrapped = np.concatenate([self.img[:, -p:], self.img, self.img[:, :p]], axis=1)
        self.padded = cv2.copyMakeBorder(wrapped, 1, 1, 0, 0, cv2.BORDER_REPLICATE)
        self.pad = p

    @staticmethod
    def load(path: str, width: int | None = None, title: str = "") -> Source:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read {path}")
        if width and width < img.shape[1]:
            img = cv2.resize(img, (width, width // 2), interpolation=cv2.INTER_AREA)
        return Source(img, title)

    def sample_u8(self, d: FloatArray) -> np.ndarray:
        """Bilinear sRGB samples (..., 3) uint8 for unit directions (..., 3) in the source frame."""
        lon, lat = dir_to_lonlat(d)
        x = (lon + math.pi) / (2 * math.pi) * self.W - 0.5 + self.pad
        y = (math.pi / 2 - lat) / math.pi * self.H - 0.5 + 1
        shp = d.shape[:-1]
        mx = x.astype(np.float32).reshape(-1, 1) if x.ndim != 2 else x.astype(np.float32)
        my = y.astype(np.float32).reshape(-1, 1) if y.ndim != 2 else y.astype(np.float32)
        out = cv2.remap(self.padded, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out.reshape(*shp, 3)

    def resampled(self, W: int, frame: FloatArray | None = None, center_lon: float = 0.0) -> np.ndarray:
        """The source as a ``W`` x ``W/2`` equirect, optionally seen in another frame.

        ``frame`` maps source directions to output directions (the solved alignment's global
        rotation), exactly as :meth:`synthetic.Scene.equirect` uses it, so a stitch and its
        reference line up pixel for pixel. Downsampling is area-averaged to avoid aliasing."""
        H = W // 2
        ss = max(1, min(4, round(self.W / W)))
        out = np.empty((H, W, 3), np.uint8)
        step = max(1, 2**20 // (W * ss * ss))
        F = np.eye(3) if frame is None else np.asarray(frame, np.float64)
        lon = (np.arange(W * ss) + 0.5) / (W * ss) * 2 * math.pi - math.pi + center_lon
        for y0 in range(0, H, step):
            y1 = min(H, y0 + step)
            lat = math.pi / 2 - (np.arange(y0 * ss, y1 * ss) + 0.5) / (H * ss) * math.pi
            LON, LAT = np.meshgrid(lon, lat)
            d = lonlat_to_dir(LON, LAT) @ F
            s = self.sample_u8(d)
            if ss > 1:
                s = u8_to_linear(s).reshape(y1 - y0, ss, W, ss, 3).mean(axis=(1, 3))
                s = np.clip(linear_to_srgb(s) * 255 + 0.5, 0, 255).astype(np.uint8)
            out[y0:y1] = s
        return out


# ------------------------------------------------------------------------------------------
# Shot plan and rendering


def plan(settings: DeriveSettings) -> list[DerivedShot]:
    """Nominal gimbal angles, a perturbed true pose, exposure and white balance per frame (seeded)."""
    rng = np.random.default_rng(settings.seed)
    shots: list[DerivedShot] = []
    k = 0
    for pitch, count in settings.rows:
        for i in range(count):
            k += 1
            # rings start at different headings, as a drone's pattern does
            yaw = ((360.0 / count) * i - 180.0 + (22.5 if count > 1 and pitch < -40 else 0.0) + 180) % 360 - 180
            R_nom = rot_from_ypr(yaw, pitch, 0.0)
            dw_cam = np.radians(rng.normal(0, settings.tilt_noise_deg, 3))
            dyaw = math.radians(rng.normal(0, settings.yaw_noise_deg))
            R_true = so3_exp(np.array([0.0, 0.0, dyaw])) @ R_nom @ so3_exp(dw_cam)
            stops = float(rng.uniform(-settings.exposure_range, settings.exposure_range))
            wb = tuple(float(v) for v in 1.0 + rng.uniform(-settings.wb_range, settings.wb_range, 3))
            shots.append(DerivedShot(f"DRV_{k:04d}.JPG", yaw, pitch, 0.0, R_true, stops, wb))  # type: ignore[arg-type]
    # the stitcher normalises to the median exposure; centring on it makes the output's brightness
    # match the source's, so the score measures stitching, not a global exposure offset
    med = float(np.median([s.exposure_stops for s in shots]))
    for s in shots:
        s.exposure_stops -= med
    if settings.drift_m > 0:
        walk = np.cumsum(np.random.default_rng(settings.seed + 100).normal(0, 1, (len(shots), 3)), axis=0)
        walk -= walk.mean(axis=0)
        walk[:, 2] *= 0.3  # barometric hold keeps height steadier than position
        walk *= settings.drift_m / np.abs(walk[:, :2]).max()
        for s, off in zip(shots, walk, strict=True):
            s.offset_m = off
    return shots


def flat_ground_dirs(d: FloatArray, center: FloatArray) -> FloatArray:
    """Directions from the panorama centre to what a camera at ``center`` sees along ``d``.

    ``center`` is in units of the altitude. Rays below the horizon hit the plane z = -1 (the
    flat-ground approximation); rays above it are at infinity and unchanged."""
    z = d[..., 2]
    dz = np.minimum(z, -1e-4)[..., None]
    c = np.asarray(center, np.float64)
    p = c + d * ((-1.0 - c[2]) / dz)
    g = p / np.linalg.norm(p, axis=-1, keepdims=True)
    return np.where((z < 0)[..., None], g, d)


def render_frame(
    src: Source,
    shot: DerivedShot,
    settings: DeriveSettings,
    rng: np.random.Generator,
) -> np.ndarray:
    """One derived frame (8-bit sRGB BGR) with lens distortion, vignetting, exposure, white
    balance, clipping and noise."""
    cam = settings.camera
    W = settings.photo_width
    H = round(W * cam.height / cam.width)
    f = cam.focal_px(W)
    s = settings.supersample
    half_diag = math.hypot(W, H) / 2
    center = shot.offset_m / settings.altitude_m if np.any(shot.offset_m) else None
    gain = (2.0**shot.exposure_stops) * np.array(shot.wb, np.float32)
    us = (np.arange(W * s) + 0.5) / s - 0.5
    out = np.empty((H, W, 3), np.uint8)
    step = max(1, 2**19 // (W * s * s))
    for y0 in range(0, H, step):
        y1 = min(H, y0 + step)
        vs = (np.arange(y0 * s, y1 * s) + 0.5) / s - 0.5
        U, V = np.meshgrid(us, vs)
        d = pixel_to_cam(U, V, f, W / 2, H / 2, cam.k1, cam.k2) @ shot.R_true.T
        if center is not None:
            d = flat_ground_dirs(d, center)
        lin = u8_to_linear(src.sample_u8(d)).reshape(y1 - y0, s, W, s, 3).mean(axis=(1, 3))
        uu, vv = np.meshgrid(np.arange(W) + 0.0, np.arange(y0, y1) + 0.0)
        r2 = ((uu - (W - 1) / 2) ** 2 + (vv - (H - 1) / 2) ** 2) / half_diag**2
        lin = lin * np.exp(cam.vignette * r2)[..., None].astype(np.float32) * gain
        srgb = linear_to_srgb(np.clip(lin, 0.0, 1.0)) * 255.0  # highlights clip, as in a real JPEG
        srgb = srgb + rng.normal(0.0, settings.noise_sigma, srgb.shape)
        out[y0:y1] = np.clip(srgb + 0.5, 0, 255).astype(np.uint8)
    return out


def _xmp(shot: DerivedShot, rel_alt: float, source_title: str) -> bytes:
    desc = (
        f"Derived frame cut by sphere-pano-stitcher from the stitched panorama '{source_title}'; "
        "not a raw drone capture. Gimbal angles are nominal; the true pose is in truth.json."
    )
    desc = desc.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
    return f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:drone-dji="http://www.dji.com/drone-dji/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    drone-dji:GimbalYawDegree="{shot.yaw:+.2f}"
    drone-dji:GimbalPitchDegree="{shot.pitch:+.2f}"
    drone-dji:GimbalRollDegree="{shot.roll:+.2f}"
    drone-dji:RelativeAltitude="{rel_alt:+.3f}">
   <dc:description><rdf:Alt><rdf:li xml:lang="x-default">{desc}</rdf:li></rdf:Alt></dc:description>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>""".encode()


def _exif(index: int, shot: DerivedShot, settings: DeriveSettings, width: int) -> bytes:
    from PIL import Image
    from PIL.TiffImagePlugin import IFDRational

    cam = settings.camera
    ex = Image.Exif()
    ex[0x010E] = "Derived frame cut from a stitched CC0 panorama (not a raw drone capture)"
    ex[0x0110] = "derived: Mini 3 Pro-like"
    ex[0x0131] = "sphere-pano-stitcher derive"
    t = f"2026:01:01 12:{(2 * index) // 60:02d}:{(2 * index) % 60:02d}"
    ex[0x0132] = t
    exposure_time = (1 / 800) * 2**shot.exposure_stops
    ex[0x8769] = {
        0x9003: t,
        0x829A: IFDRational(round(exposure_time * 1e7), 10_000_000),
        0x8827: 100,
        0x829D: IFDRational(round(cam.fnumber * 10), 10),
        0x920A: IFDRational(round(cam.focal_mm * 10), 10),
        0xA405: round(cam.focal35),
    }
    return ex.tobytes()


def write_set(
    src: Source,
    out_dir: str,
    settings: DeriveSettings | None = None,
    source_info: dict[str, object] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[list[DerivedShot], list[str]]:
    """Cut a shot set from ``src`` into ``out_dir`` (JPEGs with DJI-style XMP + ``truth.json``)."""
    st = settings or DeriveSettings()
    os.makedirs(out_dir, exist_ok=True)
    shots = plan(st)
    rng = np.random.default_rng(st.seed + 1)
    baro = np.random.default_rng(st.seed + 7).normal(0, 0.1, len(shots))
    paths = []
    for i, shot in enumerate(shots):
        img = render_frame(src, shot, st, rng)
        alt = st.altitude_m + float(shot.offset_m[2]) + float(baro[i])
        data = encode_jpeg(
            img, st.jpeg_quality, xmp=_xmp(shot, alt, src.title or "unnamed"), exif=_exif(i, shot, st, img.shape[1])
        )
        p = os.path.join(out_dir, shot.name)
        with open(p, "wb") as fh:
            fh.write(data)
        paths.append(p)
        if progress:
            progress(i + 1, len(shots))
    truth = {
        "note": (
            "Frames cut from a stitched panorama, not a raw drone capture. Poses are in the source panorama's frame."
        ),
        "source": {"title": src.title, "width": src.W, "height": src.H, **(source_info or {})},
        "settings": st.to_json(),
        "shots": [
            {
                "name": s.name,
                "gimbal_ypr_deg": [s.yaw, s.pitch, s.roll],
                "R_true": np.asarray(s.R_true).tolist(),
                "exposure_stops": s.exposure_stops,
                "white_balance_bgr": list(s.wb),
                "offset_m": np.asarray(s.offset_m).tolist(),
            }
            for s in shots
        ],
    }
    with open(os.path.join(out_dir, "truth.json"), "w") as fh:
        json.dump(truth, fh, indent=1)
    return shots, paths


def read_truth(out_dir: str) -> tuple[list[DerivedShot], dict[str, object]]:
    with open(os.path.join(out_dir, "truth.json")) as fh:
        t = json.load(fh)
    shots = [
        DerivedShot(
            s["name"],
            *s["gimbal_ypr_deg"],
            np.array(s["R_true"]),
            s["exposure_stops"],
            tuple(s["white_balance_bgr"]),
            np.array(s["offset_m"]),
        )
        for s in t["shots"]
    ]
    return shots, t


# ------------------------------------------------------------------------------------------
# Coverage of a derived set, for scoring


def coverage_mask(
    shots: list[DerivedShot], settings: DeriveSettings, W: int, frame: FloatArray | None = None
) -> np.ndarray:
    """Equirect mask (H, W) of the directions at least one frame actually photographed.

    Uses the true poses and the true lens. ``frame`` maps source to output directions, as in
    :meth:`Source.resampled`. Computed at up to 1024 px and scaled up (it is a smooth region)."""
    cam = settings.camera
    pw = settings.photo_width
    ph = round(pw * cam.height / cam.width)
    f = cam.focal_px(pw)
    w = min(W, 1024)
    h = w // 2
    lon = (np.arange(w) + 0.5) / w * 2 * math.pi - math.pi
    lat = math.pi / 2 - (np.arange(h) + 0.5) / h * math.pi
    LON, LAT = np.meshgrid(lon, lat)
    d = lonlat_to_dir(LON, LAT)
    if frame is not None:
        d = d @ np.asarray(frame, np.float64)
    seen = np.zeros((h, w), bool)
    # the distortion is mild; test against the undistorted frame shrunk by a 2 % safety margin
    from .geometry import distort_norm, distortion_ok

    for s in shots:
        c = d @ s.R_true  # world -> camera for row vectors
        z = c[..., 2]
        ok = z > 0.05
        xu = np.where(ok, c[..., 0] / np.maximum(z, 1e-6), 0)
        yu = np.where(ok, c[..., 1] / np.maximum(z, 1e-6), 0)
        xd, yd = distort_norm(xu, yu, cam.k1, cam.k2)
        ok &= distortion_ok(xu, yu, xd, yd, cam.k1, cam.k2)
        u = xd * f + pw / 2
        v = yd * f + ph / 2
        seen |= ok & (u > 0.02 * pw) & (u < 0.98 * pw) & (v > 0.02 * ph) & (v < 0.98 * ph)
    if w != W:
        seen = cv2.resize(seen.astype(np.uint8), (W, W // 2), interpolation=cv2.INTER_NEAREST) > 0
    return seen


def above_horizon_fraction(shot: DerivedShot, settings: DeriveSettings, n: int = 48) -> float:
    """Share of a frame's pixels that look above the horizon (sky, distant peaks)."""
    cam = settings.camera
    W = settings.photo_width
    H = round(W * cam.height / cam.width)
    U, V = np.meshgrid(np.linspace(0, W - 1, n), np.linspace(0, H - 1, n * 3 // 4))
    d = pixel_to_cam(U, V, cam.focal_px(W), W / 2, H / 2, cam.k1, cam.k2) @ shot.R_true.T
    return float((d[..., 2] > 0).mean())


def low_texture_fraction(img_u8: np.ndarray, threshold: float = 2.0) -> float:
    """Share of a frame with almost no local detail (clear sky, still water, haze, snow).

    The measure is the local standard deviation of grey levels over a 15 px window after a light
    blur that removes sensor noise; below ``threshold`` 8-bit levels counts as texture-free."""
    g = cv2.GaussianBlur(cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    m = cv2.blur(g, (15, 15))
    m2 = cv2.blur(g * g, (15, 15))
    sd = np.sqrt(np.maximum(m2 - m * m, 0))
    return float((sd < threshold).mean())
