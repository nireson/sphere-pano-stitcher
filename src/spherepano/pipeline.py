"""End-to-end stitching of one sphere-panorama set."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from . import fill as fill_mod
from . import output, photometric
from .align import Alignment, Log, align, load_image
from .blend import blend, choose_levels, feather_blend
from .metadata import Photo
from .photometric import Photometric
from .projection import photo_boxes
from .seams import find_seams
from .warp import warp_photo

STAGES = [  # (name, share of the total time) for overall progress
    ("Detecting features", 0.16),
    ("Matching photos", 0.16),
    ("Aligning photos", 0.06),
    ("Balancing exposure", 0.03),
    ("Finding seams", 0.12),
    ("Blending", 0.37),
    ("Filling sky", 0.04),
    ("Saving", 0.06),
]


@dataclass
class Options:
    width: int | None = None  # output width in px (height = width / 2); None = native resolution
    seam_width: int = 3072  # resolution of the seam graph cut
    jpeg_quality: int = 95
    planet: bool = True
    planet_size: int = 3000
    fill_sky: bool = True
    center: str | float = "first"  # "first" (heading of the first level photo), "north", or degrees
    parallax: bool | str = "auto"
    exposure_ev: float = 0.0  # brighten (+) or darken (-) the result, in stops
    tone_balance: float = 0.45  # 0 = one global exposure, 1 = flatten sky vs. ground
    auto_exposure: bool = True  # scale to a standard mid-grey; False keeps the photos' own exposure
    bundle_adjust: bool = True  # False: place photos by their gimbal angles only (for comparisons)
    highlight_knee: float = 0.72
    log_blend: bool = True
    seam_mode: str = "graphcut"  # "graphcut", or "nearest" (nearest photo centre, for comparisons)
    blend_mode: str = "multiband"  # "multiband", or "feather" (edge-weighted average, no seams)
    exposure_comp: bool = True  # False: no exposure/white-balance/vignetting correction (for comparisons)
    include_gps: bool = False  # copy the first photo's GPS position into the output EXIF
    debug: bool = False  # also write a seam-map overlay
    name: str | None = None


class ProgressTracker:
    def __init__(self, cb: Callable[[str, float], None] | None = None) -> None:
        self.cb = cb
        self.offsets: dict[str, tuple[float, float]] = {}
        acc = 0.0
        for name, w in STAGES:
            self.offsets[name] = (acc, w)
            acc += w

    def __call__(self, stage: str, frac: float) -> None:
        off, w = self.offsets.get(stage, (0.0, 0.0))
        if self.cb:
            self.cb(stage, min(1.0, off + w * max(0.0, min(1.0, frac))))


def heading_of(al: Alignment, photos: list[Photo], center: str | float) -> float:
    """Longitude (radians) to put in the middle of the output."""
    if isinstance(center, int | float):
        return math.radians(float(center))
    if center == "north":
        return 0.0
    L = np.asarray(al.level)
    k = next((k for k, p in enumerate(photos) if abs(p.pitch) < 30), 0)
    f = L @ al.rotations[k][:, 2]
    return math.atan2(f[0], f[1])


def output_size(native: float, requested: int | None, log: Log) -> tuple[int, int, int]:
    """(W, H, pyramid levels) with W, H multiples of 2**levels."""
    target = float(requested) if requested else native
    try:  # native output of a 12 MP set needs ~18 GB of RAM; stay out of swap on smaller machines
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        ram_gb = 64.0
    # (about 160 bytes per output pixel at the peak: 5.2 GB at 8192 px)
    cap = 8192 if ram_gb < 12 else 12288 if ram_gb < 24 else 16384 if ram_gb < 40 else 24576 if ram_gb < 96 else 32768
    if cap and target > cap:
        log(f"limiting output to {cap} px wide for {ram_gb:.0f} GB of memory")
        target = cap
    L = choose_levels(int(target))
    unit = 2**L
    W = int(max(unit * 4, round(target / (2 * unit)) * 2 * unit))
    return W, W // 2, L


def stitch(
    photos: list[Photo],
    out_dir: str,
    options: Options | None = None,
    progress: Callable[[str, float], None] | None = None,
    log: Log = print,
    set_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Stitch one set and write the panorama, preview, little planet and a JSON report.

    Returns the report as a dict, plus the solved :class:`Alignment` under ``"model"``.
    ``set_warnings`` (e.g. low sphere coverage found by ``scan``) are carried into the report.
    """
    opt = options or Options()
    t0 = time.time()
    prog = ProgressTracker(progress)
    os.makedirs(out_dir, exist_ok=True)

    sizes: dict[tuple[int, int], int] = {}
    for p in photos:
        sizes[(p.width, p.height)] = sizes.get((p.width, p.height), 0) + 1
    main = max(sizes, key=lambda s: sizes[s])
    photos = [p for p in photos if (p.width, p.height) == main]
    full_w = main[0]

    # ---- alignment and exposure
    al, cache = align(photos, use_parallax=opt.parallax, progress=prog, log=log, solve=opt.bundle_adjust)
    prog("Balancing exposure", 0.0)
    if opt.exposure_comp:
        ph: Photometric = photometric.estimate(photos, al, cache["thumbs"], log=log)
    else:
        ph = Photometric.identity(len(photos), al)

    # ---- geometry
    native = 2 * math.pi * al.f
    W, H, levels = output_size(native, opt.width, log)
    center = heading_of(al, photos, opt.center)
    log(f"output {W}x{H} (native {native:.0f}), heading {math.degrees(center):.1f} deg")

    src_w = round(al.width * min(1.0, 1.2 * W / native))
    labels: np.ndarray | None = None
    if opt.blend_mode == "feather":
        pano, cov = feather_blend(
            al,
            ph,
            W,
            H,
            center,
            lambda k: load_image(photos[k].path, full_w, src_w),
            progress=lambda f: prog("Blending", f),
            log=log,
        )
    else:
        # ---- seams at reduced resolution
        Ws = min(opt.seam_width, W)
        Ws -= Ws % 2
        Hs = Ws // 2
        seam_src_w = round(al.width * min(1.0, 1.25 * Ws / native))
        boxes = photo_boxes(al, Ws, Hs, center, margin=3)
        warps = []
        for k in range(len(photos)):
            prog("Finding seams", 0.3 * k / len(photos))
            src = load_image(photos[k].path, full_w, seam_src_w)
            warps.append(
                warp_photo(al, ph, k, src, Ws, Hs, center, boxes[k], step=4, interp=cv2.INTER_LINEAR, want_extras=True)
            )
        labels = find_seams(
            warps,
            Ws,
            Hs,
            log=log,
            progress=lambda f: prog("Finding seams", 0.3 + 0.7 * f),
            graph_cut=opt.seam_mode == "graphcut",
        )
        del warps

        # ---- full-resolution multi-band blend
        pano, cov = blend(
            al,
            ph,
            labels,
            W,
            H,
            center,
            levels,
            lambda k: load_image(photos[k].path, full_w, src_w),
            progress=lambda f: prog("Blending", f),
            log=log,
            log_domain=opt.log_blend,
        )

    # ---- holes
    prog("Filling sky", 0.0)
    hole_frac = float((cov < 0.5).mean())
    fill_info: dict[str, Any] = {"hole_fraction": hole_frac}
    if opt.fill_sky and hole_frac > 0:
        pano, fill_info = fill_mod.fill_holes(pano, cov, log=log)

    # ---- tone map and save
    prog("Saving", 0.0)
    img = tone_to_u8(pano, cov, opt)
    del pano
    base = opt.name or default_name(photos)
    heading_deg = math.degrees(center)
    paths: dict[str, str] = {}
    paths["panorama"] = os.path.join(out_dir, f"{base}_360_{W}x{H}.jpg")
    output.save_equirect(paths["panorama"], img, heading_deg, photos, opt.jpeg_quality, opt.include_gps)
    paths["preview"] = os.path.join(out_dir, f"{base}_preview.jpg")
    cv2.imwrite(paths["preview"], output.preview(img), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if opt.debug and labels is not None:
        paths["seams"] = os.path.join(out_dir, f"{base}_seams.jpg")
        cv2.imwrite(paths["seams"], seam_overlay(img, labels), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if opt.planet and hole_frac < 0.4:
        paths["planet"] = os.path.join(out_dir, f"{base}_planet.jpg")
        planet = output.little_planet(img, size=min(opt.planet_size, H * 2))
        cv2.imwrite(paths["planet"], planet, [cv2.IMWRITE_JPEG_QUALITY, 93])
    prog("Saving", 1.0)

    warnings = list(set_warnings or []) + list(al.warnings)
    if fill_info.get("left_black_fraction", 0) > 0.002:
        warnings.append(
            f"{fill_info['left_black_fraction']:.0%} of the panorama has no photo near the horizon and was left black "
            "(missing frames?)."
        )
    rag = fill_info.get("ragged_edge")
    if rag:
        warnings.append(
            f"Upper row incomplete: {rag['azimuth_fraction']:.0%} of directions have no photo above "
            f"{rag['lowest_deg']:.0f} deg, so the sky there is filled, not photographed (skipped or rejected shots?)."
        )
    result: dict[str, Any] = {
        "outputs": paths,
        "width": W,
        "height": H,
        "photos": [p.name for p in photos],
        "alignment": al.stats,
        "parallax_model": al.use_parallax,
        "focal_px": al.f,
        "warnings": warnings,
        "fill": fill_info,
        "options": asdict(opt),
        "seconds": round(time.time() - t0, 1),
    }
    report_path = os.path.join(out_dir, f"{base}_report.json")
    with open(report_path, "w") as fh:
        # file names only: the report may be shared, and absolute paths say more than they should
        saved = {**result, "outputs": {k: os.path.basename(v) for k, v in paths.items()}}
        json.dump({"result": saved, "alignment": al.to_json(), "photometric": ph.to_json()}, fh, indent=1)
    log(f"done in {result['seconds']}s -> {paths['panorama']}")
    return {**result, "model": al}


def seam_overlay(img: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The panorama with each photo's region tinted its own colour and the seams drawn on top."""
    H, W = img.shape[:2]
    lab = cv2.resize(labels.astype(np.int32), (W, H), interpolation=cv2.INTER_NEAREST)
    hues = (np.arange(int(lab.max()) + 2) * 0.618034 % 1.0 * 180).astype(np.uint8)  # golden-ratio hue steps
    hsv = np.stack([hues, np.full_like(hues, 200), np.full_like(hues, 255)], axis=1)[None]
    palette = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0].astype(np.float32)
    tint = palette[np.maximum(lab, 0)]
    out = img.astype(np.float32) * 0.62 + tint * 0.38
    out[lab < 0] = img[lab < 0]
    edges = (lab != np.roll(lab, 1, axis=1)) | (lab != np.roll(lab, 1, axis=0))
    t = max(1, W // 1024)
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((t + 1, t + 1), np.uint8)) > 0
    out[edges] = (255, 255, 255)
    return np.clip(out, 0, 255).astype(np.uint8)


def default_name(photos: list[Photo]) -> str:
    p = photos[0]
    if p.time_str:
        return "pano_" + p.time_str.replace("-", "").replace(":", "").replace(" ", "_")
    return "pano_" + os.path.splitext(p.name)[0]


def tone_to_u8(pano: np.ndarray, cov: np.ndarray, opt: Options) -> np.ndarray:
    """Local tone balance + soft highlight shoulder + dithered 8-bit, processed in strips."""
    H, W = pano.shape[:2]
    field = photometric.balance_field(pano, strength=float(opt.tone_balance), key=0.18 if opt.auto_exposure else None)
    if opt.exposure_ev:
        field += float(opt.exposure_ev) * math.log(2)
    img = np.empty(pano.shape, np.uint8)
    rng = np.random.default_rng(0)
    fh, fw = field.shape
    field_w = np.concatenate([field[:, -2:], field, field[:, :2]], axis=1)  # wrap so +-180 joins exactly
    xs = ((np.arange(W) + 0.5) * fw / W - 0.5 + 2).astype(np.float32)
    step = 512
    for y in range(0, H, step):
        y1 = min(H, y + step)
        fy0 = max(0, math.floor((y + 0.5) * fh / H - 0.5) - 1)
        fy1 = min(fh, math.ceil((y1 + 0.5) * fh / H + 0.5) + 1)
        ys = ((np.arange(y, y1) + 0.5) * fh / H - 0.5 - fy0).astype(np.float32)
        MX, MY = np.meshgrid(xs, ys)
        g = cv2.remap(field_w[fy0:fy1], MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        lin = pano[y:y1] * np.exp(g)[..., None]
        if not opt.fill_sky:
            lin[cov[y:y1] < 0.5] = 0
        img[y:y1] = photometric.to_u8(photometric.tone_map(lin, knee=float(opt.highlight_knee)), rng)
    return img
