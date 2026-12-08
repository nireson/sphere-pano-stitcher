"""Command line: ``sphere-pano scan | stitch | demo | fetch | derive | real | view``."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import replace

import cv2

from . import __version__
from .metadata import ScanResult, scan
from .pipeline import Options, stitch


def _print_scan(r: ScanResult) -> None:
    print(f"{len(r.files)} JPEG{'' if len(r.files) == 1 else 's'}, {len(r.photos)} with gimbal metadata")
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
        seen: dict[str, list[str]] = {}  # identical warnings are printed once, with a count
        for s in r.small:
            for w in s.warnings:
                seen.setdefault(w, []).append(s.photos[0].name)
        for w, names in seen.items():
            print(f"      ! {names[0]}: {w}" if len(names) == 1 else f"      ! {len(names)} groups: {w}")
    if r.rejected:
        reasons: dict[str, int] = {}
        for x in r.rejected:
            reasons[x.reason] = reasons.get(x.reason, 0) + 1
        print("  ignored: " + ", ".join(f"{v} {k}" for k, v in reasons.items()))


class _Progress:
    """One redrawn progress line on a terminal; one line per stage when output is piped."""

    def __init__(self) -> None:
        self.tty = sys.stdout.isatty()
        self.stage = ""
        self.last = -1.0
        self.open = False

    def __call__(self, stage: str, frac: float) -> None:
        if self.tty:
            if frac - self.last >= 0.005 or frac >= 1.0 or stage != self.stage:
                bar = "#" * round(frac * 24)
                done = frac >= 1.0
                print(f"\r  [{bar:<24}] {frac * 100:3.0f}%  {stage:<20}", end="\n" if done else "", flush=True)
                self.open = not done
        elif stage != self.stage:
            print(f"  {frac * 100:3.0f}%  {stage}", flush=True)
        self.stage, self.last = stage, frac

    def log(self, msg: str) -> None:
        if self.open:  # finish the progress line so the message doesn't overwrite it
            print(flush=True)
            self.open = False
        print("    " + msg, flush=True)


def _int_in(lo: int, hi: int | None = None):
    def conv(text: str) -> int:
        try:
            v = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
        if v < lo or (hi is not None and v > hi):
            raise argparse.ArgumentTypeError(
                f"must be at least {lo} (got {v})" if hi is None else f"must be between {lo} and {hi} (got {v})"
            )
        return v

    return conv


def _float_in(lo: float, hi: float):
    def conv(text: str) -> float:
        try:
            v = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"must be between {lo:g} and {hi:g} (got {v:g})")
        return v

    return conv


def _show(path: str) -> str:
    """A path relative to the current folder when it is inside it (shorter lines in a terminal)."""
    rel = os.path.relpath(path)
    return path if rel.startswith("..") else rel


def _writable(folder: str) -> bool:
    """Create ``folder`` if needed and check it can be written; print a plain message if not."""
    try:
        os.makedirs(folder, exist_ok=True)
        probe = os.path.join(folder, ".sphere-pano-write-test")
        with open(probe, "w"):
            pass
        os.remove(probe)
        return True
    except OSError as e:
        reason = e.strerror.lower() if e.strerror else str(e)
        print(f"Cannot write to {folder}: {reason}", file=sys.stderr)
        return False


def _check_paths(paths: list[str]) -> bool:
    missing = [p for p in paths if not os.path.exists(p)]
    for p in missing:
        print(f"No such file or folder: {p}", file=sys.stderr)
    return not missing


def cmd_scan(args: argparse.Namespace) -> int:
    if not _check_paths(args.paths):
        return 2
    _print_scan(scan(args.paths))
    return 0


def cmd_stitch(args: argparse.Namespace) -> int:
    if not _check_paths(args.paths):
        return 2
    r = scan(args.paths)
    _print_scan(r)
    sets = r.sets
    if args.set:
        bad = [i for i in args.set if not 0 < i <= len(sets)]
        if bad:
            print(f"No set {', '.join(map(str, bad))}: found {len(sets)} panorama set(s).", file=sys.stderr)
            return 2
        sets = [sets[i - 1] for i in args.set]
    if not sets:
        print("Nothing to stitch.")
        return 1
    opt = Options(
        width=args.width,
        planet=not args.no_planet,
        fill_sky=not args.no_fill,
        tone_balance=args.balance,
        exposure_ev=args.ev,
        auto_exposure=not args.keep_exposure,
        center="north" if args.north else "first",
        jpeg_quality=args.quality,
        seam_width=args.seam_width,
        parallax=False if args.no_parallax else "auto",
        include_gps=args.keep_gps,
        debug=args.debug,
        seam_mode=args.seams,
        blend_mode=args.blend,
    )
    for i, s in enumerate(sets):
        out = args.out or os.path.join(os.path.dirname(s.photos[0].path), "stitched")
        print(f"\n=== set {i + 1}/{len(sets)}: {s.label} -> {_show(out)}")
        if not _writable(out):
            return 2
        t0 = time.time()
        pr = _Progress()
        res = stitch(s.photos, out, opt, progress=pr, log=pr.log, set_warnings=s.warnings)
        print(f"  -> {_show(res['outputs']['panorama'])}  ({time.time() - t0:.0f}s)")
        for w in res["warnings"]:
            print("  !", w)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from . import evaluate, synthetic

    photos_dir = os.path.join(args.out, "photos")
    if not _writable(args.out):
        return 2
    n = sum(c for _, c in synthetic.DEFAULT_ROWS)
    drift = f", drone drifting up to {args.drift:g} m between shots" if args.drift > 0 else ""
    print(f"Rendering a synthetic {n}-photo sphere shoot{drift} -> {_show(photos_dir)}")
    scene, shots, _ = synthetic.write_shoot(
        photos_dir, width=args.photo_width, height=args.photo_width * 3 // 4, drift_m=args.drift
    )
    r = scan([photos_dir])
    if len(r.sets) != 1:
        print("Expected exactly one panorama set in the synthetic shoot.")
        return 1
    photos = r.sets[0].photos
    stitched_dir = os.path.join(args.out, "stitched")
    # no sky/ground tone balance and no auto exposure, so the output is directly comparable with
    # the scene rendered through the same tone curve
    base = Options(
        width=args.width,
        seam_width=min(2048, args.width),
        center="north",
        tone_balance=0.0,
        auto_exposure=False,
        debug=True,
    )
    variants: list[tuple[str, str, Options]] = [("full", "full pipeline", replace(base, name="synthetic"))]
    if args.compare:
        variants += [
            ("prior", "gimbal angles only", replace(base, name="prior", bundle_adjust=False, debug=False)),
            ("rotation", "rotation-only bundle adj.", replace(base, name="rotation", parallax=False, debug=False)),
            ("nearest", "nearest-centre seams", replace(base, name="nearest", seam_mode="nearest", debug=False)),
            ("feather", "feather blend, no seams", replace(base, name="feather", blend_mode="feather", debug=False)),
        ]

    rows = []
    full = None
    truth_path = os.path.join(stitched_dir, "synthetic_ground_truth.jpg")
    for key, label, opt in variants:
        out = stitched_dir if key == "full" else os.path.join(args.out, "compare", key)
        print(f"\n--- {label}")
        pr = _Progress()
        res = stitch(photos, out, opt, progress=pr, log=pr.log)
        for w in res["warnings"]:
            print("  !", w)
        acc = synthetic.rotation_accuracy(res["model"].rotations, res["model"].level, shots)
        truth = evaluate.truth_u8(scene, min(res["width"], 4096), acc.frame, opt)
        pano = cv2.imread(res["outputs"]["panorama"])
        sc = evaluate.score(pano, truth, acc)
        rows.append((label, res, acc, sc))
        if key == "full":
            full = res, acc, sc
            cv2.imwrite(truth_path, truth, [cv2.IMWRITE_JPEG_QUALITY, 95])

    assert full is not None
    res, acc, sc = full
    st = res["alignment"]
    print("\nResults (full pipeline)")
    print(
        f"  reprojection error      median {st['median_px']:.2f} px, rms {st['rms_px']:.2f} px "
        f"over {st['matches']:,} matches"
    )
    gain = acc.prior_median_deg / max(acc.median_deg, 1e-9)
    print(
        f"  orientation error       median {acc.median_deg:.3f} deg, max {acc.max_deg:.3f} deg "
        f"(gimbal: {acc.prior_median_deg:.2f} deg, {gain:.0f}x better)"
    )
    if acc.max_deg > acc.prior_median_deg:
        print("  !  the worst photo is placed less accurately than the gimbal angles' median (few matches?)")
    if args.drift > 0:
        err, true_rms, n_ground = evaluate.drift_error(res["model"], shots, synthetic.ALTITUDE_M, acc.frame)
        state = "chosen" if res["parallax_model"] else "not chosen"
        print(
            f"  drift model             {state}; {n_ground} ground-facing photos placed within "
            f"{err * 100:.0f} cm rms (true drift {true_rms * 100:.0f} cm)"
        )
    print(f"  PSNR vs. ground truth   {sc.psnr_photographed:.1f} dB photographed area, {sc.psnr_ground:.1f} dB ground")
    if len(rows) > 1:
        print(f"\n  {'variant':<28}{'orientation err':>17}{'ground PSNR':>13}{'photographed':>14}")
        for label, _, a, s in rows:
            print(f"  {label:<28}{a.median_deg:>13.3f} deg{s.psnr_ground:>10.1f} dB{s.psnr_photographed:>11.1f} dB")
    if args.compare:
        print("\nOpenCV's stock stitcher (cv2.Stitcher, PANORAMA mode) on the same photos")
        os.makedirs(os.path.join(args.out, "compare", "opencv"), exist_ok=True)
        b = evaluate.opencv_baseline(
            [p.path for p in photos], os.path.join(args.out, "compare", "opencv", "opencv_stitcher.jpg")
        )
        if b["ok"]:
            print(
                f"  {b['width']} x {b['height']} px in {b['seconds']} s, {b['empty_fraction']:.0%} of the frame empty;"
                " not a 360 equirectangular image, so it can't be scored against the truth"
            )
        else:
            print(f"  failed (status {b['status']}) after {b['seconds']} s")
    print()
    for k, v in res["outputs"].items():
        print(f"  {k:<10} {_show(v)}")
    print(f"  {'truth':<10} {_show(truth_path)}")
    print(f"\nOpen it in the 360 viewer:  uv run sphere-pano view {_show(res['outputs']['panorama'])}")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    from . import materials

    if args.list:
        for m in materials.MATERIALS.values():
            print(f"{m.key:<18} {m.title}  ({m.licence}, {m.creator}, {m.bytes / 1e6:.1f} MB)\n{'':<18} {m.page}")
        return 0
    try:
        materials.fetch(args.scene, args.dir)
    except materials.HashMismatchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except KeyError as e:
        print(f"error: {e.args[0]}", file=sys.stderr)
        return 2
    except OSError as e:  # network failures, HTTP errors after retries, disk errors
        print(f"error: download failed: {e}", file=sys.stderr)
        return 4
    return 0


def cmd_derive(args: argparse.Namespace) -> int:
    from . import derive

    if not os.path.isfile(args.source):
        print(f"No such file: {args.source}", file=sys.stderr)
        return 2
    if not _writable(args.out):
        return 2
    try:
        src = derive.Source.load(args.source, args.source_width, title=args.title or os.path.basename(args.source))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    st = derive.DeriveSettings(
        photo_width=args.photo_width, seed=args.seed, drift_m=args.drift, altitude_m=args.altitude
    )
    n = sum(c for _, c in st.rows)
    drift = f", {args.drift:g} m drift at {args.altitude:g} m (flat-ground approximation)" if args.drift else ""
    print(
        f"Cutting {n} frames ({st.photo_width} px, seed {st.seed}{drift}) from {src.W} x {src.H} -> {_show(args.out)}"
    )
    derive.write_set(src, args.out, st)
    print(
        "Frames cut from a stitched panorama, not a raw drone capture. True poses: "
        + _show(os.path.join(args.out, "truth.json"))
    )
    print(f"Stitch them with:  uv run sphere-pano stitch {_show(args.out)}")
    return 0


def cmd_real(args: argparse.Namespace) -> int:
    import json
    import shlex

    from . import materials, real

    keys = args.scene or list(materials.MATERIALS)
    unknown = [k for k in keys if k not in materials.MATERIALS]
    if unknown:
        print(f"Unknown scene(s) {', '.join(unknown)}; known: {', '.join(materials.MATERIALS)}", file=sys.stderr)
        return 2
    if not _writable(args.out):
        return 2
    try:
        paths = materials.fetch(keys, args.materials, log=lambda m: print("  " + m))
    except materials.HashMismatchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except OSError as e:
        print(f"error: could not get the source panoramas: {e}", file=sys.stderr)
        return 4
    scenes = {}
    for key, path in zip(keys, paths, strict=True):
        print(f"\n=== {key}: derived set cut from '{materials.MATERIALS[key].title}' (CC0, Wikimedia Commons)")
        scenes[key] = real.run_scene(
            key,
            path,
            args.out,
            width=args.width,
            photo_width=args.photo_width,
            source_width=args.source_width,
            seed=args.seed,
            compare=args.compare,
            parallax_test=args.parallax_test and key == keys[0],
            opencv=not args.no_opencv,
            log=lambda m: print(m, flush=True),
        )
    command = "uv run sphere-pano real " + " ".join(shlex.quote(a) for a in (args.argv or []))
    settings = {
        "width": args.width,
        "photo_width": args.photo_width,
        "source_width": args.source_width,
        "seed": args.seed,
        "compare": args.compare,
        "parallax_test": args.parallax_test,
    }
    results_path = args.results or os.path.join(args.out, "real-results.json")
    doc = real.write_results(results_path, scenes, command.strip(), settings)
    print(f"\n  {'scene':<18}{'orientation':>14}{'gimbal':>9}{'PSNR':>9}{'SSIM':>8}{'matches':>9}")
    for key, sc in scenes.items():
        f = sc["variants"]["full"]
        print(
            f"  {key:<18}{f['orientation_median_deg']:>10.3f} deg{f['gimbal_median_deg']:>7.2f}°"
            f"{f['psnr_db']:>7.1f}dB{f['ssim']:>8.3f}{f['matches']:>9,}"
        )
    print(f"\nResults: {_show(results_path)}  (scores are an upper bound: see the 'about' field)")
    status = 0
    if args.check:
        with open(args.check) as fh:
            ref = json.load(fh)
        problems = real.compare_results(doc, ref)
        if problems:
            print(f"\nDiffers from {args.check} beyond the stated tolerance:", file=sys.stderr)
            for p in problems[:40]:
                print("  " + p, file=sys.stderr)
            status = 1
        else:
            print(f"Matches {args.check} within tolerance {real.TOLERANCE}.")
    for p in real.sanity_problems(doc):
        print(f"error: {p}", file=sys.stderr)
        status = 1
    return status


def cmd_view(args: argparse.Namespace) -> int:
    from .viewer import serve

    if not os.path.isfile(args.path):
        print(f"No such file: {args.path}", file=sys.stderr)
        return 2
    from PIL import Image

    try:
        with Image.open(args.path) as im:
            fmt, (w, h) = im.format, im.size
    except Exception:  # any decode failure means the browser can't show it either
        fmt, w, h = None, 0, 0
    if fmt != "JPEG":
        print(f"Not a readable JPEG: {args.path}", file=sys.stderr)
        return 2
    if abs(w - 2 * h) > 2:
        print(f"Note: {w} x {h} is not 2:1, so this is probably not an equirectangular panorama.")
    serve(args.path, port=args.port, open_browser=not args.no_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sphere-pano",
        description="Stitch drone sphere panoramas into 360 images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  sphere-pano scan /Volumes/SDCARD/DCIM            list the panorama sets on a card\n"
            "  sphere-pano stitch /Volumes/SDCARD/DCIM -o out   stitch every set found\n"
            "  sphere-pano demo --compare                       synthetic shoot, stitched and scored\n"
            "  sphere-pano real --compare                       real CC0 drone spheres: cut, stitch, score\n"
            "  sphere-pano view out/pano_..._360_8192x4096.jpg  open a result in the WebGL viewer"
        ),
    )
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("scan", help="list the panorama sets found in folders/files")
    a.add_argument("paths", nargs="+", help="folders and/or JPEGs")
    a.set_defaults(func=cmd_scan)

    b = sub.add_parser("stitch", help="stitch panorama set(s)")
    b.add_argument("paths", nargs="+", help="folders and/or JPEGs (an SD card's DCIM folder works as is)")
    b.add_argument("-o", "--out", help="output folder (default: a 'stitched' folder next to the photos)")
    b.add_argument("--set", type=int, action="append", help="only stitch set N (from `scan`); repeatable")
    b.add_argument(
        "--width", type=_int_in(256, 32768), default=None, help="output width in px (default: native resolution)"
    )
    b.add_argument("--no-planet", action="store_true", help="skip the little-planet image")
    b.add_argument("--no-fill", action="store_true", help="leave the uncovered sky black")
    b.add_argument("--balance", type=_float_in(0, 1), default=0.45, help="sky/ground tone balance 0..1 (default 0.45)")
    b.add_argument("--ev", type=_float_in(-5, 5), default=0.0, help="brightness adjustment in stops (-5..5)")
    b.add_argument(
        "--keep-exposure",
        action="store_true",
        help="keep the photos' own exposure instead of normalising the brightness",
    )
    b.add_argument("--north", action="store_true", help="centre the image on north, not the first photo")
    b.add_argument("--quality", type=_int_in(1, 100), default=95, help="JPEG quality 1..100 (default 95)")
    b.add_argument("--seam-width", type=_int_in(256), default=3072, help="resolution of the seam search (default 3072)")
    b.add_argument("--no-parallax", action="store_true", help="pure-rotation model (no drift correction)")
    b.add_argument("--keep-gps", action="store_true", help="copy the GPS position into the output EXIF")
    b.add_argument("--debug", action="store_true", help="also write a seam-map overlay")
    b.add_argument(
        "--seams",
        choices=("graphcut", "nearest"),
        default="graphcut",
        help="seam method (default graphcut; nearest = nearest photo centre, for comparison)",
    )
    b.add_argument(
        "--blend",
        choices=("multiband", "feather"),
        default="multiband",
        help="blend method (default multiband; feather = edge-weighted average with no seams, for comparison)",
    )
    b.set_defaults(func=cmd_stitch)

    d = sub.add_parser(
        "demo",
        help="render a synthetic shoot with known ground truth and stitch it",
        description=(
            "Render a synthetic drone sphere shoot (23 photos with gimbal noise, per-shot exposure and "
            "wind drift), stitch it, and score the result against the scene it was rendered from."
        ),
    )
    d.add_argument("-o", "--out", default="demo-output", help="output folder (default: demo-output)")
    d.add_argument(
        "--width",
        type=_int_in(256),
        default=2048,
        help="panorama width (default 2048; peak memory about 1.5 GB at 2048, 3.5 GB at 6144)",
    )
    d.add_argument(
        "--photo-width",
        type=_int_in(160),
        default=640,
        help="synthetic photo width (default 640; 4000 gives 12 MP photos, time and memory: docs/engineering.md)",
    )
    d.add_argument(
        "--drift",
        type=_float_in(0, 3),
        default=0.4,
        help="how far the simulated drone drifts between shots, in metres (default 0.4; 0 = perfect hover)",
    )
    d.add_argument(
        "--compare",
        action="store_true",
        help=(
            "also stitch with the gimbal angles only, a rotation-only model, naive seams, a feather "
            "blend and OpenCV's stitcher, and print a comparison"
        ),
    )
    d.set_defaults(func=cmd_demo)

    fe = sub.add_parser(
        "fetch",
        help="download the CC0 source panoramas used by `real` and check their hashes",
        description="Download the CC0 drone panoramas from Wikimedia Commons, one at a time, and check SHA-1/SHA-256.",
    )
    fe.add_argument("--scene", action="append", help="only this scene (repeatable; default all)")
    fe.add_argument("--dir", default=None, help="where to put them (default: ./materials or $SPHERE_PANO_MATERIALS)")
    fe.add_argument("--list", action="store_true", help="list the sources and exit")
    fe.set_defaults(func=cmd_fetch)

    dv = sub.add_parser(
        "derive",
        help="cut a drone-style shot set from any equirectangular panorama",
        description=(
            "Cut a seeded drone-style shot set (DJI-style sphere pattern, Mini 3 Pro-like lens, gimbal noise, "
            "per-shot exposure) from a 2:1 equirectangular panorama. The frames are cut from a stitched "
            "panorama, not a raw drone capture; their true poses go to truth.json."
        ),
    )
    dv.add_argument("source", help="a 2:1 equirectangular JPEG")
    dv.add_argument("out", help="folder for the frames")
    dv.add_argument("--photo-width", type=_int_in(160, 4032), default=1344, help="frame width (default 1344)")
    dv.add_argument("--source-width", type=_int_in(512), default=None, help="downscale the source first")
    dv.add_argument("--seed", type=int, default=7, help="random seed (default 7)")
    dv.add_argument("--drift", type=_float_in(0, 5), default=0.0, help="drift between shots in metres (default 0)")
    dv.add_argument("--altitude", type=_float_in(2, 1000), default=100.0, help="height above ground, m (default 100)")
    dv.add_argument("--title", default=None, help="source title to record in each frame's XMP")
    dv.set_defaults(func=cmd_derive)

    rl = sub.add_parser(
        "real",
        help="cut derived sets from real CC0 drone spheres, stitch them and score them against the source",
        description=(
            "For each scene: fetch the CC0 source panorama (hash-checked), cut a seeded derived shot set, stitch "
            "it, and score it against the source (PSNR/SSIM on the photographed area without the filled zenith "
            "and nadir, orientation error against the cut poses). Writes images and a results JSON."
        ),
    )
    rl.add_argument("--scene", action="append", help="eyrieux, crotte or lac-grand-desert (repeatable; default all)")
    rl.add_argument("--materials", default=None, help="folder with the source panoramas (default ./materials)")
    rl.add_argument("-o", "--out", default="real-output", help="output folder (default real-output)")
    rl.add_argument("--results", default=None, help="results JSON path (default <out>/real-results.json)")
    rl.add_argument("--width", type=_int_in(512, 8192), default=4096, help="panorama width (default 4096)")
    rl.add_argument("--photo-width", type=_int_in(160, 4032), default=1344, help="derived frame width (default 1344)")
    rl.add_argument("--source-width", type=_int_in(512), default=None, help="downscale the source first (CI uses 4096)")
    rl.add_argument("--seed", type=int, default=7, help="random seed for the derived sets (default 7)")
    rl.add_argument("--compare", action="store_true", help="also run the ablations and OpenCV's stitcher")
    rl.add_argument("--no-opencv", action="store_true", help="skip OpenCV's stitcher in --compare (it is slow)")
    rl.add_argument(
        "--parallax-test",
        action="store_true",
        help="on the first scene, add a low-altitude drift test (flat-ground approximation)",
    )
    rl.add_argument("--check", default=None, help="compare with a committed results JSON; exit 1 if outside tolerance")
    rl.set_defaults(func=cmd_real)

    v = sub.add_parser("view", help="open a 360 JPEG in the local WebGL viewer")
    v.add_argument("path", help="an equirectangular JPEG")
    v.add_argument(
        "--port", type=_int_in(0, 65535), default=8723, help="local port (default 8723; 0 picks any free port)"
    )
    v.add_argument("--no-browser", action="store_true", help="print the URL instead of opening a browser")
    v.set_defaults(func=cmd_view)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    # line-buffered stdout, so errors on stderr land after the lines that came before them even
    # when both are redirected to one file
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        with contextlib.suppress(ValueError, OSError):
            reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)
    args.argv = list(sys.argv[2:] if argv is None else argv[1:])
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
