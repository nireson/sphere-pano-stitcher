"""Command line: ``sphere-pano scan | stitch | demo | view``."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence

from . import __version__
from .metadata import ScanResult, scan
from .pipeline import Options, stitch


def _print_scan(r: ScanResult) -> None:
    print(f"{len(r.files)} JPEGs, {len(r.photos)} with gimbal metadata")
    for i, s in enumerate(r.sets):
        p0, p1 = s.photos[0], s.photos[-1]
        alt = f"  alt {p0.rel_alt:.0f} m" if p0.rel_alt is not None else ""
        print(
            f"  [{i + 1}] {p0.time_str or ''}  {len(s.photos)} photos  {p0.name} .. {p1.name}  "
            f"covers {s.coverage:.0%}{alt}"
        )
        for w in s.warnings:
            print(f"      ! {w}")
    if r.small:
        n = sum(len(s.photos) for s in r.small)
        print(f"  skipped {n} photo(s) in {len(r.small)} group(s) that are not panorama sets")
    if r.rejected:
        reasons: dict[str, int] = {}
        for x in r.rejected:
            reasons[x.reason] = reasons.get(x.reason, 0) + 1
        print("  ignored: " + ", ".join(f"{v} {k}" for k, v in reasons.items()))


def _progress_printer():
    last = [-1.0]

    def prog(stage: str, frac: float) -> None:
        if frac - last[0] >= 0.05 or frac >= 1.0:
            last[0] = frac
            print(f"  {frac * 100:5.1f}%  {stage}", flush=True)

    return prog


def _log(msg: str) -> None:
    print("    " + msg, flush=True)


def cmd_scan(args: argparse.Namespace) -> int:
    _print_scan(scan(args.paths))
    return 0


def cmd_stitch(args: argparse.Namespace) -> int:
    r = scan(args.paths)
    _print_scan(r)
    sets = r.sets
    if args.set:
        sets = [sets[i - 1] for i in args.set if 0 < i <= len(sets)]
    if not sets:
        print("Nothing to stitch.")
        return 1
    opt = Options(
        width=args.width,
        planet=not args.no_planet,
        fill_sky=not args.no_fill,
        tone_balance=args.balance,
        exposure_ev=args.ev,
        center="north" if args.north else "first",
        jpeg_quality=args.quality,
        seam_width=args.seam_width,
        parallax=False if args.no_parallax else "auto",
        include_gps=args.keep_gps,
        debug=args.debug,
    )
    for i, s in enumerate(sets):
        out = args.out or os.path.join(os.path.dirname(s.photos[0].path), "stitched")
        print(f"\n=== set {i + 1}/{len(sets)}: {s.label} -> {out}")
        t0 = time.time()
        res = stitch(s.photos, out, opt, progress=_progress_printer(), log=_log)
        print(f"  -> {res['outputs']['panorama']}  ({time.time() - t0:.0f}s)")
        for w in res["warnings"]:
            print("  !", w)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from . import synthetic

    photos_dir = os.path.join(args.out, "photos")
    print(f"Rendering a synthetic {sum(c for _, c in synthetic.DEFAULT_ROWS)}-photo sphere shoot -> {photos_dir}")
    scene, shots, _ = synthetic.write_shoot(photos_dir, width=args.photo_width, height=args.photo_width * 3 // 4)
    r = scan([photos_dir])
    if len(r.sets) != 1:
        print("Expected exactly one panorama set in the synthetic shoot.")
        return 1
    stitched_dir = os.path.join(args.out, "stitched")
    opt = Options(width=args.width, seam_width=min(2048, args.width), center="north", name="synthetic")
    res = stitch(r.sets[0].photos, stitched_dir, opt, progress=_progress_printer(), log=_log)
    truth = os.path.join(stitched_dir, "synthetic_ground_truth.jpg")
    synthetic.save_linear(truth, scene.equirect(res["width"]))

    acc = synthetic.rotation_accuracy(res["model"].rotations, res["model"].level, shots)
    st = res["alignment"]
    print("\nResults")
    print(
        f"  reprojection error      median {st['median_px']:.2f} px, rms {st['rms_px']:.2f} px "
        f"over {st['matches']} matches"
    )
    print(
        f"  orientation error       median {acc.median_deg:.3f} deg, max {acc.max_deg:.3f} deg "
        f"(gimbal prior: median {acc.prior_median_deg:.2f} deg)"
    )
    print(f"  global offset (gauge)   {acc.global_offset_deg:.3f} deg")
    for k, v in res["outputs"].items():
        print(f"  {k:<10} {v}")
    print(f"  {'truth':<10} {truth}")
    print(f"\nOpen it in the 360 viewer:  sphere-pano view {res['outputs']['panorama']}")
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    from .viewer import serve

    serve(args.path, port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sphere-pano", description="Stitch drone sphere panoramas into 360 images.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("scan", help="list the panorama sets found in folders/files")
    a.add_argument("paths", nargs="+")
    a.set_defaults(func=cmd_scan)

    b = sub.add_parser("stitch", help="stitch panorama set(s)")
    b.add_argument("paths", nargs="+", help="folders and/or JPEGs (an SD card's DCIM folder works as is)")
    b.add_argument("-o", "--out", help="output folder (default: a 'stitched' folder next to the photos)")
    b.add_argument("--set", type=int, action="append", help="only stitch set N (from `scan`); repeatable")
    b.add_argument("--width", type=int, default=None, help="output width in px (default: native resolution)")
    b.add_argument("--no-planet", action="store_true", help="skip the little-planet image")
    b.add_argument("--no-fill", action="store_true", help="leave the uncovered sky black")
    b.add_argument("--balance", type=float, default=0.45, help="sky/ground tone balance 0..1 (default 0.45)")
    b.add_argument("--ev", type=float, default=0.0, help="brightness adjustment in stops")
    b.add_argument("--north", action="store_true", help="centre the image on north, not the first photo")
    b.add_argument("--quality", type=int, default=95, help="JPEG quality (default 95)")
    b.add_argument("--seam-width", type=int, default=3072, help="resolution of the seam search (default 3072)")
    b.add_argument("--no-parallax", action="store_true", help="pure-rotation model (no drift correction)")
    b.add_argument("--keep-gps", action="store_true", help="copy the GPS position into the output EXIF")
    b.add_argument("--debug", action="store_true", help="also write a seam-map overlay")
    b.set_defaults(func=cmd_stitch)

    d = sub.add_parser("demo", help="render a synthetic shoot with known ground truth and stitch it")
    d.add_argument("-o", "--out", default="demo-output", help="output folder (default: demo-output)")
    d.add_argument("--width", type=int, default=2048, help="panorama width (default 2048)")
    d.add_argument("--photo-width", type=int, default=640, help="synthetic photo width (default 640)")
    d.set_defaults(func=cmd_demo)

    v = sub.add_parser("view", help="open a 360 JPEG in the local WebGL viewer")
    v.add_argument("path", help="an equirectangular JPEG")
    v.add_argument("--port", type=int, default=8723)
    v.add_argument("--no-browser", action="store_true")
    v.set_defaults(func=cmd_view)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
