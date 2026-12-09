"""Stitch derived shot sets cut from real CC0 panoramas and score them against their source.

For each scene: cut a seeded drone-style set from the source panorama (:mod:`.derive`), stitch it,
and compare the result with the source resampled into the stitch's own frame.

What the scores mean, and what they don't:

* The reference is itself a stitch (DJI's on-drone stitcher made it), so its own seams are in it
  and its zenith and nadir are synthesised. The top 15° and bottom 20° are excluded, and so is
  anything no derived frame photographed (the sky above the top ring is filled, not shot).
* The frames come from that same panorama, so there is no real parallax and no moving content
  between frames. Agreement with the source is therefore an **upper bound** on what a real
  capture of the same scene would score.
* Orientation error compares the solved rotations with the true cut poses, after removing one
  global rotation (a gauge freedom, not an error).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from . import derive, evaluate, synthetic
from .derive import DeriveSettings, Source
from .geometry import angle_between, rot_from_ypr
from .metadata import scan
from .photometric import u8_to_linear
from .pipeline import Options, stitch, tone_to_u8

TOP_EXCLUDE_DEG = 15.0  # the source's zenith is filled by DJI's stitcher
BOTTOM_EXCLUDE_DEG = 20.0  # ... and so is its nadir (the drone's own body is patched out)
GROUND_BELOW_DEG = -10.0

# tolerances for --check: what a re-run on another machine may differ by
TOLERANCE = {"deg": 0.02, "db": 0.3, "ssim": 0.005, "frac": 0.05}

Log = Callable[[str], None]


# ------------------------------------------------------------------------------------------
# metrics


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Structural similarity (Wang et al. 2004) of two 8-bit images, on luma, 11 px Gaussian window."""

    def luma(x: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float64) if x.ndim == 3 else x.astype(np.float64)

    x, y = luma(a), luma(b)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def g(z: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(z, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    return ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))


def masked_psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    d = a[mask].astype(np.float64) - b[mask].astype(np.float64)
    mse = float(np.mean(d * d))
    return 99.0 if mse == 0 else 10 * math.log10(255.0**2 / mse)


def lat_rows(H: int) -> np.ndarray:
    return 90.0 - (np.arange(H) + 0.5) / H * 180.0


def scored_mask(coverage: np.ndarray) -> np.ndarray:
    """Photographed by a derived frame, and outside the source's filled zenith and nadir."""
    H = coverage.shape[0]
    lat = lat_rows(H)[:, None]
    band = (lat < 90.0 - TOP_EXCLUDE_DEG) & (lat > -90.0 + BOTTOM_EXCLUDE_DEG)
    return coverage & band


def score_pair(stitched: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if stitched.shape != reference.shape:
        stitched = cv2.resize(stitched, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_AREA)
    # erode so the SSIM window never straddles the mask edge (filled sky next to photographed sky)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    ground = inner & (lat_rows(mask.shape[0])[:, None] < GROUND_BELOW_DEG)
    s = ssim_map(stitched, reference)
    return {
        "psnr_db": round(masked_psnr(stitched, reference, inner), 2),
        "psnr_ground_db": round(masked_psnr(stitched, reference, ground), 2),
        "ssim": round(float(s[inner].mean()), 4),
        "scored_fraction": round(float(inner.mean()), 3),
    }


def reference_u8(src: Source, W: int, frame: np.ndarray, opt: Options) -> np.ndarray:
    """The source panorama in the stitch's frame, through the same tone curve as the output."""
    ref = src.resampled(W, frame=frame)
    lin = u8_to_linear(ref)
    return tone_to_u8(lin, np.ones(lin.shape[:2], np.float32), opt)


def per_photo(
    res: dict[str, Any], shots: list[derive.DerivedShot], frame: np.ndarray, st: DeriveSettings, photos_dir: str
) -> list[dict[str, Any]]:
    """Diagnostics per frame: ring, matches kept, orientation error, sky share, texture-free share."""
    al = res["model"]
    by_name = {s.name: s for s in shots}
    L = np.asarray(al.level)
    per_img = al.stats.get("per_image") or [None] * len(res["photos"])
    rows = []
    # the gimbal error is measured the same way as the solved one: up to one global rotation
    _, prior_deg = synthetic.gauge_fixed_errors(
        [rot_from_ypr(by_name[n].yaw, by_name[n].pitch, by_name[n].roll) for n in res["photos"]],
        [by_name[n] for n in res["photos"]],  # type: ignore[misc]
    )
    for k, name in enumerate(res["photos"]):
        s = by_name[name]
        img = cv2.imread(os.path.join(photos_dir, name))
        rows.append(
            {
                "name": name,
                "gimbal_pitch_deg": s.pitch,
                "gimbal_yaw_deg": s.yaw,
                "matches": None if per_img[k] is None else int(per_img[k]),
                "gimbal_error_deg": round(float(prior_deg[k]), 3),
                "orientation_error_deg": round(math.degrees(angle_between(frame @ s.R_true, L @ al.rotations[k])), 4),
                "above_horizon_fraction": round(derive.above_horizon_fraction(s, st), 3),
                "low_texture_fraction": round(derive.low_texture_fraction(img), 3),
            }
        )
    return rows


def ring_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for pitch in sorted({r["gimbal_pitch_deg"] for r in rows}, reverse=True):
        rs = [r for r in rows if r["gimbal_pitch_deg"] == pitch]
        m = [r["matches"] for r in rs if r["matches"] is not None]
        out.append(
            {
                "gimbal_pitch_deg": pitch,
                "photos": len(rs),
                "median_matches": int(np.median(m)) if m else None,
                "min_matches": int(min(m)) if m else None,
                "median_orientation_error_deg": round(float(np.median([r["orientation_error_deg"] for r in rs])), 4),
                "median_low_texture_fraction": round(float(np.median([r["low_texture_fraction"] for r in rs])), 3),
            }
        )
    return out


# ------------------------------------------------------------------------------------------
# one scene


def _stitch_and_score(
    photos: list[Any],
    shots: list[derive.DerivedShot],
    src: Source,
    st: DeriveSettings,
    out: str,
    opt: Options,
    log: Log,
) -> tuple[dict[str, Any], dict[str, Any], synthetic.RotationAccuracy]:
    t0 = time.time()
    res = stitch(photos, out, opt, log=lambda _m: None)
    seconds = round(time.time() - t0, 1)
    by_name = {s.name: s for s in shots}
    ordered = [by_name[n] for n in res["photos"]]
    acc = synthetic.rotation_accuracy(res["model"].rotations, res["model"].level, ordered)  # type: ignore[arg-type]
    pano = cv2.imread(res["outputs"]["panorama"])
    W = pano.shape[1]
    ref = reference_u8(src, W, acc.frame, opt)
    cov = derive.coverage_mask(shots, st, W, frame=acc.frame)
    sc = score_pair(pano, ref, scored_mask(cov))
    st_al = res["alignment"]
    row = {
        "orientation_median_deg": round(acc.median_deg, 4),
        "orientation_max_deg": round(acc.max_deg, 4),
        "gimbal_median_deg": round(acc.prior_median_deg, 3),
        **sc,
        "matches": int(st_al.get("matches", 0)),
        "reprojection_median_px": round(float(st_al["median_px"]), 3) if "median_px" in st_al else None,
        "parallax_model": bool(res["parallax_model"]),
        "seconds": seconds,
    }
    log(
        f"    orientation {row['orientation_median_deg']:.3f} deg median (gimbal {row['gimbal_median_deg']:.2f}), "
        f"PSNR {row['psnr_db']:.1f} dB, SSIM {row['ssim']:.3f}, {row['matches']:,} matches, {seconds:.0f} s"
    )
    return row, res, acc


def run_scene(
    key: str,
    source_path: str,
    out_dir: str,
    width: int = 4096,
    photo_width: int = 1344,
    source_width: int | None = None,
    seed: int = 7,
    compare: bool = False,
    parallax_test: bool = False,
    opencv: bool = True,
    log: Log = print,
) -> dict[str, Any]:
    """Cut, stitch and score one scene. Writes images under ``out_dir/<key>`` and returns the numbers."""
    from .materials import MATERIALS

    m = MATERIALS.get(key)
    title = m.title if m else os.path.basename(source_path)
    src = Source.load(source_path, source_width, title=title)
    base_dir = os.path.join(out_dir, key)
    photos_dir = os.path.join(base_dir, "photos")
    st = DeriveSettings(photo_width=photo_width, seed=seed, altitude_m=m.altitude_m if m else 100.0)
    info = {"url": m.url, "page": m.page, "creator": m.creator, "licence": m.licence, "sha256": m.sha256} if m else {}
    log(f"  cutting {sum(c for _, c in st.rows)} frames ({photo_width} px) from {title} ({src.W} px)")
    t0 = time.time()
    shots, _ = derive.write_set(src, photos_dir, st, source_info=info)
    cut_s = round(time.time() - t0, 1)
    r = scan([photos_dir])
    if len(r.sets) != 1:
        raise RuntimeError(f"expected one panorama set in {photos_dir}, found {len(r.sets)}")
    photos = r.sets[0].photos

    base = Options(
        width=width,
        seam_width=min(3072, width),
        center="north",
        tone_balance=0.0,  # no sky/ground balance and no auto exposure, so the output is directly
        auto_exposure=False,  # comparable with the source through the same tone curve
        planet_size=min(2048, width // 2),
    )
    variants: list[tuple[str, str, Options]] = [("full", "full pipeline", replace(base, name=key, debug=True))]
    if compare:
        variants += [
            (
                "gimbal_only",
                "gimbal angles only",
                replace(base, name=f"{key}_gimbal", bundle_adjust=False, planet=False),
            ),
            (
                "rotation_only",
                "rotation-only bundle adj.",
                replace(base, name=f"{key}_rotation", parallax=False, planet=False),
            ),
            (
                "nearest_seams",
                "nearest-centre seams",
                replace(base, name=f"{key}_nearest", seam_mode="nearest", planet=False),
            ),
            (
                "feather_blend",
                "feather blend",
                replace(base, name=f"{key}_feather", blend_mode="feather", planet=False),
            ),
            (
                "no_exposure_comp",
                "no exposure compensation",
                replace(base, name=f"{key}_noexp", exposure_comp=False, planet=False),
            ),
        ]
    result: dict[str, Any] = {
        "source": {"key": key, "title": title, "width_used": src.W, **info},
        "derived_set": {
            "photos": len(shots),
            "photo_size": [photo_width, round(photo_width * st.camera.height / st.camera.width)],
            "camera": st.camera.name,
            "rows": [list(x) for x in st.rows],
            "gimbal_noise": f"{st.tilt_noise_deg:g} deg tilt/roll, {st.yaw_noise_deg:g} deg yaw (1 sigma)",
            "exposure_range_stops": st.exposure_range,
            "seed": seed,
            "seconds_to_cut": cut_s,
        },
        "variants": {},
    }
    full_res = None
    for vkey, label, opt in variants:
        out = os.path.join(base_dir, "stitched" if vkey == "full" else os.path.join("compare", vkey))
        log(f"  - {label}")
        row, res, acc = _stitch_and_score(photos, shots, src, st, out, opt, log)
        result["variants"][vkey] = row
        if vkey == "full":
            full_res = res
            result["outputs"] = {k: os.path.relpath(v, out_dir) for k, v in res["outputs"].items()}
            result["per_photo"] = per_photo(res, shots, acc.frame, st, photos_dir)
            result["rings"] = ring_summary(result["per_photo"])
            result["warnings"] = res["warnings"]
            ref = reference_u8(src, res["width"], acc.frame, opt)
            ref_path = os.path.join(out, f"{key}_source_reference.jpg")
            cv2.imwrite(ref_path, ref, [cv2.IMWRITE_JPEG_QUALITY, 92])
            result["outputs"]["source_reference"] = os.path.relpath(ref_path, out_dir)
    assert full_res is not None
    if compare and opencv:
        log("  - OpenCV cv2.Stitcher (PANORAMA mode) on the same frames")
        os.makedirs(os.path.join(base_dir, "compare", "opencv"), exist_ok=True)
        b = evaluate.opencv_baseline(
            [p.path for p in photos], os.path.join(base_dir, "compare", "opencv", f"{key}_opencv_stitcher.jpg")
        )
        b.pop("path", None)
        result["opencv_stitcher"] = b
        log(f"    {b}")
    if parallax_test:
        result["parallax_test"] = parallax_experiment(src, base_dir, base, key, photo_width, seed, log)
    return result


def parallax_experiment(
    src: Source,
    base_dir: str,
    base: Options,
    key: str,
    photo_width: int,
    seed: int,
    log: Log,
    drift_m: float = 0.6,
    altitude_m: float = 15.0,
) -> dict[str, Any]:
    """Low-altitude drift, simulated with the flat-ground approximation: does the drift model help?"""
    st = DeriveSettings(photo_width=photo_width, seed=seed, drift_m=drift_m, altitude_m=altitude_m)
    d = os.path.join(base_dir, "parallax")
    log(f"  parallax test: {drift_m:g} m of drift at {altitude_m:g} m (flat-ground approximation)")
    shots, _ = derive.write_set(src, os.path.join(d, "photos"), st)
    photos = scan([os.path.join(d, "photos")]).sets[0].photos
    out: dict[str, Any] = {
        "drift_m": drift_m,
        "altitude_m": altitude_m,
        "note": "Simulated drift: flat-ground homography from one panorama, not real parallax.",
        "variants": {},
    }
    for vkey, opt in (
        ("gimbal_only", replace(base, name=f"{key}_px_gimbal", bundle_adjust=False, planet=False)),
        ("rotation_only", replace(base, name=f"{key}_px_rotation", parallax=False, planet=False)),
        ("full", replace(base, name=f"{key}_px_full", planet=False)),
    ):
        log(f"  - {vkey}")
        row, res, acc = _stitch_and_score(photos, shots, src, st, os.path.join(d, vkey), opt, log)
        if vkey != "gimbal_only":
            err, true_rms, _n = evaluate.drift_error(res["model"], shots, altitude_m, acc.frame)  # type: ignore[arg-type]
            row["drift_error_rms_m"] = round(err, 3)
            row["true_drift_rms_m"] = round(true_rms, 3)
        out["variants"][vkey] = row
    return out


# ------------------------------------------------------------------------------------------
# reproducibility


def hardware() -> str:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            cpu = (
                subprocess.run(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
                ).stdout.strip()
                or cpu
            )
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        ram_s = f", {ram:.0f} GB RAM"
    except (ValueError, OSError, AttributeError):
        ram_s = ""
    return f"{cpu}, {os.cpu_count()} CPUs{ram_s}, {platform.system()} {platform.release()}"


def compare_results(new: dict[str, Any], ref: dict[str, Any], tol: dict[str, float] = TOLERANCE) -> list[str]:
    """Differences between two results files beyond the stated tolerance (timings are ignored)."""
    problems: list[str] = []

    def walk(a: Any, b: Any, path: str) -> None:
        if isinstance(b, dict):
            for k, v in b.items():
                if k in ("seconds", "seconds_to_cut", "hardware", "generated", "outputs", "command", "warnings"):
                    continue
                if not isinstance(a, dict) or k not in a:
                    problems.append(f"{path}.{k}: missing")
                    continue
                walk(a[k], v, f"{path}.{k}")
        elif isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b):
                problems.append(f"{path}: length differs")
                return
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, f"{path}[{i}]")
        elif isinstance(b, bool) or b is None or isinstance(b, str):
            if a != b:
                problems.append(f"{path}: {a!r} != {b!r}")
        elif isinstance(b, int | float):
            if not isinstance(a, int | float):
                problems.append(f"{path}: {a!r} is not a number")
                return
            name = path.rsplit(".", 1)[-1]
            if name.endswith("_deg"):
                t = tol["deg"]
            elif name.endswith("_db"):
                t = tol["db"]
            elif name == "ssim":
                t = tol["ssim"]
            else:  # counts and fractions: relative
                t = tol["frac"] * max(abs(b), 1.0)
            if abs(a - b) > t + 1e-12:
                problems.append(f"{path}: {a} vs {b} (tolerance {t:g})")

    walk(new, ref, "")
    return problems


def sanity_problems(results: dict[str, Any]) -> list[str]:
    """Clear failures that should make the command exit non-zero (used by CI)."""
    out = []
    for key, sc in results.get("scenes", {}).items():
        f = sc["variants"]["full"]
        if f["orientation_median_deg"] >= f["gimbal_median_deg"]:
            out.append(f"{key}: bundle adjustment did not beat the gimbal angles")
        if f["psnr_db"] < 20.0:
            out.append(f"{key}: PSNR {f['psnr_db']} dB against the source is too low")
    return out


def write_results(path: str, scenes: dict[str, Any], command: str, settings: dict[str, Any]) -> dict[str, Any]:
    doc = {
        "about": (
            "Derived shot sets cut from stitched CC0 drone panoramas (not raw drone captures), stitched by this "
            "pipeline and scored against the source panorama in the photographed area, excluding the top "
            f"{TOP_EXCLUDE_DEG:g} deg and bottom {BOTTOM_EXCLUDE_DEG:g} deg that DJI's stitcher filled. The source "
            "has its own seams and no parallax between the cut frames, so these scores are an upper bound."
        ),
        "command": command,
        "settings": settings,
        "hardware": hardware(),
        "tolerance": TOLERANCE,
        "scenes": scenes,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    return doc
