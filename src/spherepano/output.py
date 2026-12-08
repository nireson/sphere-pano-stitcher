"""Writing results: JPEG with GPano (photo sphere) XMP and EXIF, and little-planet renders.

The GPano XMP block is what makes Facebook, Google Photos, Kuula and most 360 viewers recognise a
JPEG as an equirectangular panorama.
"""

from __future__ import annotations

import math
import re
import struct

import cv2
import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from . import __version__
from .metadata import Photo

SOFTWARE = f"sphere-pano-stitcher {__version__}"
XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"


def gpano_xmp(W: int, H: int, heading_deg: float, n_photos: int, first_time: str | None = None) -> bytes:
    created = f'\n    GPano:FirstPhotoDate="{first_time.replace(" ", "T")}"' if first_time else ""
    xmp = f"""<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="{SOFTWARE}">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:GPano="http://ns.google.com/photos/1.0/panorama/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    GPano:UsePanoramaViewer="True"
    GPano:ProjectionType="equirectangular"
    GPano:CroppedAreaImageWidthPixels="{W}"
    GPano:CroppedAreaImageHeightPixels="{H}"
    GPano:FullPanoWidthPixels="{W}"
    GPano:FullPanoHeightPixels="{H}"
    GPano:CroppedAreaLeftPixels="0"
    GPano:CroppedAreaTopPixels="0"
    GPano:PoseHeadingDegrees="{heading_deg % 360:.1f}"
    GPano:InitialViewHeadingDegrees="{heading_deg % 360:.1f}"
    GPano:SourcePhotosCount="{n_photos}"
    GPano:StitchingSoftware="{SOFTWARE}"{created}
    xmp:CreatorTool="{SOFTWARE}"/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""
    return xmp.encode("utf-8")


def read_gpano(path: str) -> dict[str, str]:
    """GPano attributes of a JPEG (empty if it has none)."""
    with open(path, "rb") as fh:
        head = fh.read(256 * 1024).decode("utf-8", errors="replace")
    return dict(re.findall(r'GPano:(\w+)="([^"]*)"', head))


def exif_bytes(first: Photo | None, W: int, H: int, include_gps: bool = False) -> bytes:
    ex = Image.Exif()
    ex[0x0131] = SOFTWARE
    if first is not None and first.model:
        ex[0x0110] = first.model
    if first is not None and first.time_str:
        dt = first.time_str.replace("-", ":")
        ex[0x0132] = dt
        ex[0x8769] = {0x9003: dt, 0x9004: dt, 0xA002: W, 0xA003: H}
    if include_gps and first is not None and first.lat is not None and first.lon is not None:

        def dms(v: float) -> tuple[IFDRational, IFDRational, IFDRational]:
            v = abs(v)
            d = int(v)
            m = int((v - d) * 60)
            s = (v - d - m / 60) * 3600
            return IFDRational(d, 1), IFDRational(m, 1), IFDRational(round(s * 10000), 10000)

        gps: dict[int, object] = {
            0: b"\x02\x03\x00\x00",
            1: "N" if first.lat >= 0 else "S",
            2: dms(first.lat),
            3: "E" if first.lon >= 0 else "W",
            4: dms(first.lon),
        }
        if first.abs_alt is not None:
            gps[5] = 0 if first.abs_alt >= 0 else 1
            gps[6] = IFDRational(round(abs(first.abs_alt) * 100), 100)
        ex[0x8825] = gps
    try:
        return ex.tobytes()
    except Exception:
        return b""


def _app1(payload: bytes) -> bytes:
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def encode_jpeg(img_u8: np.ndarray, quality: int = 95, xmp: bytes | None = None, exif: bytes | None = None) -> bytes:
    """Encode with OpenCV, then replace its JFIF APP0 segment with EXIF and XMP APP1 segments."""
    ok, buf = cv2.imencode(".jpg", img_u8, [cv2.IMWRITE_JPEG_QUALITY, int(quality), cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    if not ok:
        raise OSError("JPEG encoding failed")
    data = buf.tobytes()
    pos = 2
    if data[2:4] == b"\xff\xe0":
        pos = 4 + struct.unpack(">H", data[4:6])[0]
    segs = b""
    if exif:
        if not exif.startswith(b"Exif\x00\x00"):
            exif = b"Exif\x00\x00" + exif
        if len(exif) < 65530:
            segs += _app1(exif)
    if xmp and len(XMP_HEADER) + len(xmp) < 65530:
        segs += _app1(XMP_HEADER + xmp)
    return b"\xff\xd8" + segs + data[pos:]


def save_equirect(
    path: str, img_u8: np.ndarray, heading_deg: float, photos: list[Photo], quality: int = 95, include_gps: bool = False
) -> None:
    H, W = img_u8.shape[:2]
    first = photos[0] if photos else None
    xmp = gpano_xmp(W, H, heading_deg, len(photos), first.time_str if first else None)
    data = encode_jpeg(img_u8, quality, xmp, exif_bytes(first, W, H, include_gps))
    with open(path, "wb") as fh:
        fh.write(data)


def little_planet(equi: np.ndarray, size: int = 3000, fov_deg: float = 250.0, rotation_deg: float = 0.0) -> np.ndarray:
    """Stereographic projection looking straight down: nadir in the middle, sky around the edge."""
    H, W = equi.shape[:2]
    scale = size / 2 / math.tan(math.radians(fov_deg) / 4)
    ax = np.arange(size, dtype=np.float32) + 0.5 - size / 2
    X, Y = np.meshgrid(ax, ax)
    theta = 2 * np.arctan(np.sqrt(X * X + Y * Y) / scale)  # angle from the nadir
    lon = np.arctan2(X, -Y) + math.radians(rotation_deg)
    lat = theta - math.pi / 2
    mx = ((lon / (2 * math.pi) + 0.5) % 1.0) * W - 0.5
    my = np.clip((math.pi / 2 - lat) / math.pi * H - 0.5, 0, H - 1)
    return cv2.remap(equi, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


def preview(equi_u8: np.ndarray, width: int = 4096) -> np.ndarray:
    W = equi_u8.shape[1]
    if width >= W:
        return equi_u8
    return cv2.resize(equi_u8, (width, width // 2), interpolation=cv2.INTER_AREA)
