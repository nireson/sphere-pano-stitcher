"""Reading drone photo metadata (EXIF + DJI ``drone-dji`` XMP) and grouping photos into panorama sets.

DJI drones write the gimbal's world-referenced yaw/pitch/roll, GPS position, altitude above the
take-off point and (on some models) a calibrated focal length into an XMP packet in every JPEG.
Those angles are the starting point for the alignment.
"""

from __future__ import annotations

import itertools
import math
import mmap
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np
from PIL import Image

from .geometry import FloatArray, rot_from_ypr

JPEG_EXT = {".jpg", ".jpeg"}
FALLBACK_HFOV_DEG = 84.0  # diagonal field of view assumed when EXIF has no focal length
METRES_PER_DEG_LAT = 111_320.0


@dataclass
class Photo:
    path: str
    name: str
    width: int
    height: int
    yaw: float
    pitch: float
    roll: float
    time: float | None = None  # seconds since the epoch (capture time); only differences matter
    time_str: str | None = None
    lat: float | None = None
    lon: float | None = None
    rel_alt: float | None = None
    abs_alt: float | None = None
    focal35: float | None = None
    exposure_time: float | None = None
    iso: float | None = None
    fnumber: float | None = None
    model: str | None = None
    calibrated_focal_px: float | None = None

    @property
    def exposure_value(self) -> float | None:
        """log2 of the relative exposure (larger = more light recorded per unit of scene radiance)."""
        if not self.exposure_time or not self.iso:
            return None
        n = self.fnumber or 1.0
        return math.log2(self.exposure_time * self.iso / (n * n))

    def rotation(self) -> FloatArray:
        return rot_from_ypr(self.yaw, self.pitch, self.roll)

    def forward(self) -> FloatArray:
        return self.rotation()[:, 2]


@dataclass
class Rejected:
    path: str
    name: str
    reason: str


@dataclass
class PanoSet:
    photos: list[Photo]
    warnings: list[str] = field(default_factory=list)
    coverage: float = 0.0
    complete: bool = True

    @property
    def label(self) -> str:
        t = self.photos[0].time_str
        return f"{t} - {len(self.photos)} photos" if t else f"{len(self.photos)} photos"


@dataclass
class ScanResult:
    files: list[str]
    photos: list[Photo]
    rejected: list[Rejected]
    sets: list[PanoSet]
    small: list[PanoSet]


# ------------------------------------------------------------------------------------------
# XMP / EXIF parsing

_XMP_RE = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.S)


def _xmp_value(xmp: str, key: str) -> str | None:
    """A ``drone-dji:<key>`` value in either attribute or element form."""
    m = re.search(r"(?:drone-dji|drone):" + key + r'\s*=\s*"([^"]*)"', xmp)
    if m:
        return m.group(1)
    m = re.search(r"<(?:drone-dji|drone):" + key + r">([^<]*)<", xmp)
    return m.group(1) if m else None


def _xmp_qname(xmp: str, qname: str) -> str | None:
    m = re.search(re.escape(qname) + r'\s*=\s*"([^"]*)"', xmp)
    if m:
        return m.group(1)
    m = re.search("<" + re.escape(qname) + r">([^<]*)<", xmp)
    return m.group(1) if m else None


def _num(s: object) -> float | None:
    if s is None:
        return None
    try:
        if isinstance(s, tuple) and len(s) == 2:
            return float(s[0]) / float(s[1]) if s[1] else None
        v = float(s)  # type: ignore[arg-type]
        return None if math.isnan(v) else v
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def read_xmp(path: str) -> str:
    with open(path, "rb") as fh:
        head = fh.read(512 * 1024)
    m = _XMP_RE.search(head)
    return m.group(0).decode("utf-8", errors="replace") if m else ""


def parse_time(s: str | None) -> tuple[float | None, str | None]:
    if not s:
        return None, None
    s = str(s).strip().replace("\x00", "")
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            dt = datetime.strptime(s[:25] if "%z" in fmt else s[:19], fmt)
        except ValueError:
            continue
        return dt.timestamp(), dt.strftime("%Y-%m-%d %H:%M:%S")
    return None, None


def jpeg_is_complete(path: str) -> bool:
    """True when the main image's compressed data ends with an EOI marker.

    An interrupted card copy leaves a JPEG that most decoders still open, with the missing rows
    filled grey; stitching that would paste a grey block into the panorama. The marker segments
    are walked up to the first start-of-scan (so an EXIF thumbnail's own EOI doesn't count), and
    then an EOI must follow. Entropy-coded data can't contain 0xFFD9, so this is exact."""
    try:
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            n, pos = len(mm), 2
            while pos + 4 <= n:
                if mm[pos] != 0xFF:
                    return False
                marker = mm[pos + 1]
                if marker == 0xFF:  # fill byte
                    pos += 1
                    continue
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # no length field
                    pos += 2
                    continue
                if marker == 0xD9:
                    return False  # EOI before any image data
                seg = int.from_bytes(mm[pos + 2 : pos + 4], "big")
                if marker == 0xDA:  # start of scan: the image data follows
                    return mm.find(b"\xff\xd9", pos + 2 + seg) >= 0
                pos += 2 + seg
            return False
    except (OSError, ValueError):
        return False


def read_photo(path: str) -> Photo | Rejected:
    name = os.path.basename(path)
    if os.path.splitext(name)[1].lower() not in JPEG_EXT:
        return Rejected(path, name, "not a JPEG")
    try:
        with open(path, "rb") as fh:
            magic = fh.read(3)
        xmp = read_xmp(path)
    except OSError as e:
        return Rejected(path, name, f"unreadable ({e})")
    if magic != b"\xff\xd8\xff":
        return Rejected(path, name, "not a readable JPEG")
    if not jpeg_is_complete(path):
        return Rejected(path, name, "truncated JPEG (incomplete copy?)")
    if re.search(r"GPano:ProjectionType\s*=\s*\"equirectangular\"|<GPano:ProjectionType>equirectangular", xmp):
        return Rejected(path, name, "already a stitched panorama")
    yaw = _num(_xmp_value(xmp, "GimbalYawDegree"))
    pitch = _num(_xmp_value(xmp, "GimbalPitchDegree"))
    if yaw is None or pitch is None:
        return Rejected(path, name, "no gimbal angles in XMP")
    roll = _num(_xmp_value(xmp, "GimbalRollDegree")) or 0.0

    try:
        with Image.open(path) as im:
            width, height = im.size
            exif = im.getexif()
            sub = exif.get_ifd(0x8769)
    except Exception as e:
        return Rejected(path, name, f"unreadable image ({e})")
    if exif.get(0x0112, 1) in (6, 8):  # rotated orientation
        width, height = height, width

    t, tstr = parse_time(_xmp_qname(xmp, "xmp:CreateDate") or sub.get(0x9003) or exif.get(0x0132))
    model = exif.get(0x0110)
    p = Photo(
        path=path,
        name=name,
        width=int(width),
        height=int(height),
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        time=t,
        time_str=tstr,
        lat=_num(_xmp_value(xmp, "GpsLatitude")),
        # DJI firmware spells it both ways
        lon=_num(_xmp_value(xmp, "GpsLongitude") or _xmp_value(xmp, "GpsLongtitude")),
        rel_alt=_num(_xmp_value(xmp, "RelativeAltitude")),
        abs_alt=_num(_xmp_value(xmp, "AbsoluteAltitude")),
        focal35=_num(sub.get(0xA405)),
        exposure_time=_num(sub.get(0x829A)),
        iso=_num(sub.get(0x8827)),
        fnumber=_num(sub.get(0x829D)),
        model=str(model).strip("\x00 ") if model else None,
    )
    cf = _num(_xmp_value(xmp, "CalibratedFocalLength"))
    if cf and 0.3 * width < cf < 3 * width:
        p.calibrated_focal_px = cf
    return p


def default_focal_px(p: Photo) -> float:
    """Focal length in pixels: calibrated value, else 35 mm equivalent, else a typical drone lens."""
    if p.calibrated_focal_px:
        return p.calibrated_focal_px
    diag = math.hypot(p.width, p.height)
    if p.focal35 and p.focal35 > 5:
        return p.focal35 * diag / math.hypot(36, 24)
    return diag / 2 / math.tan(math.radians(FALLBACK_HFOV_DEG / 2))


# ------------------------------------------------------------------------------------------
# Discovery and grouping


def find_images(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "stitched")
                out.extend(
                    os.path.join(root, f)
                    for f in sorted(files)
                    if not f.startswith(".") and os.path.splitext(f)[1].lower() in JPEG_EXT
                )
        elif os.path.isfile(p):
            out.append(p)
    seen: set[str] = set()
    res = []
    for p in out:
        rp = os.path.realpath(p)
        if rp not in seen:
            seen.add(rp)
            res.append(p)
    return res


def _natural_key(s: str) -> list[int | str]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _gps_dist(a: Photo, b: Photo) -> float:
    if a.lat is None or b.lat is None or a.lon is None or b.lon is None:
        return 0.0
    dy = (a.lat - b.lat) * METRES_PER_DEG_LAT
    dx = (a.lon - b.lon) * METRES_PER_DEG_LAT * math.cos(math.radians(a.lat))
    return math.hypot(dx, dy)


def sphere_coverage(photos: list[Photo], n: int = 3000) -> float:
    """Fraction of the sphere seen by at least one photo, from the gimbal angles alone."""
    if not photos:
        return 0.0
    p0 = photos[0]
    fr = default_focal_px(p0) / p0.width
    hx, hy = 0.5 / fr, 0.5 * (p0.height / p0.width) / fr
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    phi = math.pi * (3 - math.sqrt(5)) * i  # Fibonacci sphere
    pts = np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)
    seen = np.zeros(n, bool)
    for p in photos:
        c = pts @ p.rotation()  # world -> camera for row vectors
        cz = np.maximum(c[:, 2], 1e-6)
        seen |= (c[:, 2] > 0.05) & (np.abs(c[:, 0] / cz) <= hx) & (np.abs(c[:, 1] / cz) <= hy)
    return float(seen.mean())


def _distinct_directions(photos: list[Photo], min_deg: float = 8.0) -> int:
    reps: list[FloatArray] = []
    c = math.cos(math.radians(min_deg))
    for p in photos:
        f = p.forward()
        if all(float(f @ r) < c for r in reps):
            reps.append(f)
    return len(reps)


def _should_split(
    prev: Photo, cur: Photo, group: list[Photo], max_gap_s: float, max_move_m: float, max_alt_m: float
) -> bool:
    if prev.time is not None and cur.time is not None and cur.time - prev.time > max_gap_s:
        return True
    if (prev.width, prev.height) != (cur.width, cur.height):
        return True
    if _gps_dist(prev, cur) > max_move_m:
        return True
    if prev.rel_alt is not None and cur.rel_alt is not None and abs(prev.rel_alt - cur.rel_alt) > max_alt_m:
        return True
    # a direction already shot in this group (not a quick retake) means a new panorama started
    fwd = cur.forward()
    return any(
        float(fwd @ q.forward()) > math.cos(math.radians(6))
        and (cur.time is None or q.time is None or abs(cur.time - q.time) > 3.0)
        for q in group
    )


def group_sets(
    photos: list[Photo],
    max_gap_s: float = 10.0,
    max_move_m: float = 25.0,
    max_alt_m: float = 8.0,
    min_photos: int = 6,
) -> tuple[list[PanoSet], list[PanoSet]]:
    """Split photos into panorama sets by capture time, position, altitude and repeated directions.

    Returns (usable sets, groups that are too small or don't look like a panorama).
    """
    if not photos:
        return [], []
    ordered = sorted(photos, key=lambda p: (p.time if p.time is not None else 0.0, _natural_key(p.name)))
    groups: list[list[Photo]] = [[ordered[0]]]
    resized: set[int] = set()  # groups that border another group only because the image size changed
    for prev, cur in itertools.pairwise(ordered):
        if _should_split(prev, cur, groups[-1], max_gap_s, max_move_m, max_alt_m):
            if (prev.width, prev.height) != (cur.width, cur.height) and not _should_split(
                prev, replace(cur, width=prev.width, height=prev.height), groups[-1], max_gap_s, max_move_m, max_alt_m
            ):
                resized |= {len(groups) - 1, len(groups)}
            groups.append([cur])
        else:
            groups[-1].append(cur)

    good, small = [], []
    for gi, g in enumerate(groups):
        s = PanoSet(photos=g, coverage=sphere_coverage(g))
        dirs = _distinct_directions(g)
        if gi in resized:
            for j in (gi - 1, gi + 1):
                if j in resized and 0 <= j < len(groups) and groups[j][0].width != g[0].width:
                    o = groups[j]
                    s.warnings.append(
                        f"{g[0].name}..{g[-1].name} are {g[0].width}x{g[0].height} but {o[0].name}..{o[-1].name} "
                        f"are {o[0].width}x{o[0].height} (resized or re-exported?); different sizes are stitched "
                        "as separate sets."
                    )
                    break
        if len(g) < min_photos or dirs < 4:
            s.complete = False
            if dirs < 4 and len(g) >= min_photos:
                s.warnings.append(
                    f"{len(g)} photos in only {dirs} directions: bursts or brackets, not a panorama "
                    "(a set needs photos in at least 4 distinct directions)."
                )
            else:
                s.warnings.append(
                    f"Only {len(g)} photo(s): a panorama set needs at least {min_photos} photos "
                    "in at least 4 distinct directions."
                )
            small.append(s)
            continue
        if s.coverage < 0.55:
            s.complete = False
            s.warnings.append(f"These photos cover only {s.coverage:.0%} of the sphere; expect large filled areas.")
        good.append(s)
    return good, small


def scan(paths: Iterable[str], progress: Callable[[int, int], None] | None = None) -> ScanResult:
    files = find_images(paths)
    photos: list[Photo] = []
    rejected: list[Rejected] = []
    seen: dict[tuple[object, ...], str] = {}
    for k, f in enumerate(files):
        r = read_photo(f)
        if isinstance(r, Photo):
            # the same frame copied into two folders would match itself perfectly and skew the solve
            key = (r.time_str, r.yaw, r.pitch, r.roll, r.width, r.height, os.path.getsize(f))
            if r.time_str and key in seen:
                rejected.append(Rejected(f, r.name, "duplicate of another photo"))
            else:
                seen[key] = f
                photos.append(r)
        else:
            rejected.append(r)
        if progress:
            progress(k + 1, len(files))
    sets, small = group_sets(photos)
    return ScanResult(files, photos, rejected, sets, small)
