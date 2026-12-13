"""Make the committed sample set from a folder of DJI sphere frames: downscaled, GPS removed.

    uv run python scripts/make_sample_set.py /path/to/001_0104 materials/inlet-sample

Each frame is resized (Lanczos) and re-encoded by Pillow, which writes no metadata at all. Then
exiftool copies back an allowlist of tags the stitcher reads: camera model, capture time, exposure,
focal length, and the DJI XMP gimbal and flight angles plus the height above take-off. Nothing
else is copied, so GPS (EXIF and drone-dji XMP), absolute altitude, serial numbers, maker notes
and the embedded thumbnail never reach the output. The script then re-reads every output file and
fails if any GPS, latitude, longitude or serial-number tag is present. The source folder is only
read. Needs exiftool on PATH.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

KEEP = [
    "-EXIF:Make",
    "-EXIF:Model",
    "-EXIF:Orientation",
    "-EXIF:DateTimeOriginal",
    "-EXIF:CreateDate",
    "-EXIF:ModifyDate",
    "-EXIF:ExposureTime",
    "-EXIF:FNumber",
    "-EXIF:ISO",
    "-EXIF:ExposureCompensation",
    "-EXIF:FocalLength",
    "-EXIF:FocalLengthIn35mmFormat",
    "-EXIF:ColorSpace",
    "-XMP-xmp:CreateDate",
    "-XMP-xmp:ModifyDate",
    "-XMP-tiff:Make",
    "-XMP-tiff:Model",
    "-XMP-drone-dji:RelativeAltitude",
    "-XMP-drone-dji:GimbalRollDegree",
    "-XMP-drone-dji:GimbalYawDegree",
    "-XMP-drone-dji:GimbalPitchDegree",
    "-XMP-drone-dji:FlightRollDegree",
    "-XMP-drone-dji:FlightYawDegree",
    "-XMP-drone-dji:FlightPitchDegree",
    "-XMP-drone-dji:ProductName",
]
FORBIDDEN = ("gps", "latitude", "longitude", "serial", "absolutealtitude")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--quality", type=int, default=85)
    a = ap.parse_args()
    if not shutil.which("exiftool"):
        print("exiftool not found on PATH", file=sys.stderr)
        return 2
    frames = sorted(p for p in a.src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    if not frames:
        print(f"no JPEGs in {a.src}", file=sys.stderr)
        return 2
    a.dst.mkdir(parents=True, exist_ok=True)
    outs = []
    for src in frames:
        out = a.dst / (src.stem + ".jpg")
        with Image.open(src) as im:
            h = round(im.height * a.width / im.width)
            im.convert("RGB").resize((a.width, h), Image.LANCZOS).save(out, "JPEG", quality=a.quality, optimize=True)
        subprocess.run(
            ["exiftool", "-q", "-q", "-overwrite_original", "-tagsFromFile", str(src), *KEEP, str(out)],
            check=True,
        )
        outs.append(out)
    dump = subprocess.run(
        ["exiftool", "-a", "-G1", "-s", *map(str, outs)], check=True, capture_output=True, text=True
    ).stdout
    bad = [line for line in dump.splitlines() if any(k in line.lower() for k in FORBIDDEN)]
    if bad:
        for out in outs:
            out.unlink()
        print("refusing: location or serial tags survived:\n" + "\n".join(bad[:5]), file=sys.stderr)
        return 1
    size = sum(o.stat().st_size for o in outs)
    print(f"{len(outs)} frames -> {a.dst} ({size / 1e6:.1f} MB), no GPS or serial tags")
    return 0


if __name__ == "__main__":
    sys.exit(main())
