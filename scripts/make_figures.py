"""Regenerate the synthetic figures in docs/ from a fresh synthetic demo run.

    uv run python scripts/make_figures.py [--work /tmp/spherepano-figures]

Runs ``sphere-pano demo --compare`` (synthetic data only, nothing personal), then writes:

  docs/synthetic-equirect.jpg      the stitched panorama
  docs/synthetic-ground-truth.jpg  the scene rendered directly, in the same frame and tone curve
  docs/synthetic-planet.jpg        little-planet render
  docs/seams.jpg                   graph-cut seams: each photo's region tinted, seams in white
  docs/matches.jpg                 RootSIFT + MAGSAC++ inliers between two neighbouring frames
  docs/drift-crop.jpg              ground detail at 1.5 m drift: truth | rotation-only | drift model
  docs/blend-ablation.jpg          moving clouds: feather vs. nearest-centre seams vs. graph cut
  docs/drift-sweep.svg             ground PSNR and orientation error vs. drift, both models
  docs/opencv-baseline.jpg         OpenCV's stock cv2.Stitcher on the same photos vs. this pipeline
  docs/orientation-error.svg       per-photo orientation error, gimbal angles vs. solved
  docs/results.json                the numbers quoted in docs/synthetic-results.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spherepano import evaluate, synthetic
from spherepano.cli import main as cli_main
from spherepano.features import detect, match_pair
from spherepano.geometry import angle_between, rot_from_ypr
from spherepano.metadata import default_focal_px, scan
from spherepano.output import little_planet
from spherepano.pipeline import Options

DOCS = Path(__file__).resolve().parent.parent / "docs"
DRIFT_M = 0.4
SWEEP_M = (0.0, 0.4, 0.8, 1.5)  # drift amplitudes for the sweep figure
TIMES = "\u00d7"  # multiplication sign
INK, MUTED, BLUE, ORANGE = "#191919", "#57606a", "#257de0", "#f47230"


def font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def save_jpg(path: Path, img: np.ndarray, width: int | None = None, q: int = 88) -> None:
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    print(f"  {path.relative_to(DOCS.parent)}  {img.shape[1]}x{img.shape[0]}  {path.stat().st_size // 1024} KB")


def label_panels(
    panels: list[np.ndarray], titles: list[str], gap: int = 8, border: bool = False, size: int = 19
) -> np.ndarray:
    """Panels side by side on white, each with a caption above (optionally a 1 px grey frame)."""
    h = max(p.shape[0] for p in panels)
    cap = round(size * 1.6) + 8  # caption strip, with a little air above the image
    W = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    canvas = Image.new("RGB", (W, h + cap), "white")
    draw = ImageDraw.Draw(canvas)
    f = font(size)
    x = 0
    for p, t in zip(panels, titles, strict=True):
        canvas.paste(Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)), (x, cap))
        if border:
            draw.rectangle((x, cap, x + p.shape[1] - 1, cap + p.shape[0] - 1), outline="#9a9a9a")
        draw.text((x + 12, round(size * 0.3)), t, fill=INK, font=f)
        x += p.shape[1] + gap
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def per_photo_errors(report: dict, shots: list[synthetic.Shot]) -> tuple[np.ndarray, np.ndarray]:
    al = report["alignment"]
    lvl = np.array(al["level"])
    rots = [np.array(R) for R in al["rotations"]]
    acc = synthetic.rotation_accuracy(rots, lvl, shots)
    G = acc.frame
    solved = np.degrees([angle_between(G @ s.R_true, lvl @ R) for R, s in zip(rots, shots, strict=True)])
    prior_R = [rot_from_ypr(s.yaw, s.pitch, s.roll) for s in shots]
    pa = synthetic.rotation_accuracy(prior_R, np.eye(3), shots)
    prior = np.degrees([angle_between(pa.frame @ s.R_true, R) for R, s in zip(prior_R, shots, strict=True)])
    return prior, solved


def error_svg(prior: np.ndarray, solved: np.ndarray, rows: list[tuple[float, int]]) -> str:
    """Dot plot, log scale: one column per photo, grouped by gimbal pitch row."""
    n = len(prior)
    W, H, L, R, T, B = 760, 320, 64, 16, 62, 58
    pw, ph = W - L - R, H - T - B
    lo, hi = 0.005, 10.0

    def y(v: float) -> float:
        v = min(max(v, lo), hi)
        return T + ph * (1 - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)))

    def x(k: int) -> float:
        return L + pw * (k + 0.5) / n

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
        'aria-labelledby="t d">',
        "<title id='t'>Orientation error per photo</title>",
        f"<desc id='d'>Gimbal angles: median {np.median(prior):.2f} degrees. After bundle adjustment: "
        f"median {np.median(solved):.3f} degrees.</desc>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{L}" y="20" font-size="14" font-weight="600" fill="{INK}">'
        "Orientation error per photo (degrees, log scale)</text>",
    ]
    for v in (0.01, 0.1, 1.0, 10.0):
        yy = y(v)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e6e6e6" stroke-width="1"/>')
        out.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" font-size="12" text-anchor="end" fill="{MUTED}">{v:g}°</text>')
    # pitch-row groups along the bottom
    k = 0
    for pitch, count in rows:
        x0, x1 = x(k) - pw / n / 2 + 3, x(k + count - 1) + pw / n / 2 - 3
        out.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{T + ph + 10}" y2="{T + ph + 10}" stroke="#bdbdbd"/>')
        label = "nadir" if pitch <= -89 else f"{pitch:+.0f}° row"
        out.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{T + ph + 26}" font-size="12" text-anchor="middle" '
            f'fill="{MUTED}">{label}</text>'
        )
        k += count
    out.append(
        f'<text x="{L + pw / 2:.1f}" y="{H - 8}" font-size="12" text-anchor="middle" fill="{MUTED}">'
        "photo, by gimbal pitch row</text>"
    )
    for k in range(n):
        out.append(
            f'<line x1="{x(k):.1f}" x2="{x(k):.1f}" y1="{y(prior[k]):.1f}" y2="{y(solved[k]):.1f}" '
            'stroke="#d0d0d0" stroke-width="1"/>'
        )
        for v, c, name in ((prior[k], ORANGE, "gimbal angles"), (solved[k], BLUE, "bundle adjusted")):
            out.append(
                f'<circle cx="{x(k):.1f}" cy="{y(v):.1f}" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2">'
                f"<title>photo {k + 1}, {name}: {v:.3f}°</title></circle>"
            )
    # legend (two series) with the medians
    lx = L
    for i, (c, name, med) in enumerate(
        ((ORANGE, "gimbal angles", np.median(prior)), (BLUE, "after bundle adjustment", np.median(solved)))
    ):
        xx = lx + i * 230
        out.append(f'<circle cx="{xx + 5}" cy="40" r="5" fill="{c}"/>')
        out.append(
            f'<text x="{xx + 15}" y="44" font-size="12" fill="{INK}">{name} '
            f'<tspan fill="{MUTED}">(median {med:.2g}°)</tspan></text>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def matches_figure(photos_dir: Path, a: int, b: int) -> np.ndarray:
    ph = scan([str(photos_dir)]).sets[0].photos
    pa_, pb_ = ph[a], ph[b]
    ia, ib = cv2.imread(pa_.path), cv2.imread(pb_.path)
    fa = detect(cv2.cvtColor(ia, cv2.COLOR_BGR2GRAY))
    fb = detect(cv2.cvtColor(ib, cv2.COLOR_BGR2GRAY))
    w, h = pa_.width, pa_.height
    r = match_pair(fa, fb, pa_.rotation(), pb_.rotation(), default_focal_px(pa_), w, h, guide_px=0.16 * w)
    assert r is not None
    pa, pb = r
    gap = 16
    canvas = np.full((h, 2 * w + gap, 3), 255, np.uint8)
    canvas[:, :w], canvas[:, w + gap :] = ia, ib
    # colour each match by how well one homography (a pure rotation between the two views)
    # explains it: green under 1 px, amber 1-2 px, red beyond
    Hm, _ = cv2.findHomography(pa.astype(np.float32), pb.astype(np.float32), 0)
    proj = cv2.perspectiveTransform(pa.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 2)
    resid = np.linalg.norm(proj - pb, axis=1)
    colours = {"under 1 px": (90, 200, 40), "1-2 px": (30, 170, 250), "over 2 px": (60, 60, 230)}
    rng = np.random.default_rng(0)
    sel = rng.choice(len(pa), min(90, len(pa)), replace=False)
    bins = np.digitize(resid, [1.0, 2.0])  # 0, 1, 2 = the three colours in order
    over = canvas.copy()
    for k in sel:
        c = list(colours.values())[bins[k]]
        p = (round(pa[k, 0]), round(pa[k, 1]))
        q = (round(pb[k, 0] + w + gap), round(pb[k, 1]))
        cv2.line(over, p, q, c, 2, cv2.LINE_AA)
        cv2.circle(over, p, 3, c, -1, cv2.LINE_AA)
        cv2.circle(over, q, 3, c, -1, cv2.LINE_AA)
    canvas = cv2.addWeighted(over, 0.9, canvas, 0.1, 0)
    # legend strip under the photos
    leg = Image.new("RGB", (canvas.shape[1], 44), "white")
    dr = ImageDraw.Draw(leg)
    f = font(22)
    x = 12
    dr.text((x, 10), "residual to one homography:", fill=MUTED, font=f)
    x += round(dr.textlength("residual to one homography:", font=f)) + 18
    for name, (bb, gg, rr) in colours.items():
        n_sel = int((bins[sel] == list(colours).index(name)).sum())
        dr.line((x, 23, x + 28, 23), fill=(rr, gg, bb), width=4)
        label = f"{name} ({n_sel})"
        dr.text((x + 36, 10), label, fill=INK, font=f)
        x += 36 + round(dr.textlength(label, font=f)) + 26
    canvas = np.vstack([canvas, cv2.cvtColor(np.asarray(leg), cv2.COLOR_RGB2BGR)])
    title = f"{len(pa)} inlier matches between neighbouring photos {a + 1} and {b + 1} in the -20° row (90 drawn)"
    return label_panels([canvas], [title], size=24)


def drift_crop(
    truth: np.ndarray, rot: np.ndarray, full: np.ndarray, truth_rot: np.ndarray, zoom: int = 3
) -> np.ndarray:
    """Find the ground window where the rotation-only stitch differs most from the truth.

    Each stitch is compared with the truth rendered in its own solved frame (``truth_rot`` for the
    rotation-only one), so a global gauge rotation isn't counted as error."""
    H, W = truth.shape[:2]
    err = np.abs(rot.astype(np.float32) - truth_rot.astype(np.float32)).mean(2)
    err[: int(H * 0.6)] = 0  # ground well below the horizon only
    cw, ch = 150, 90
    score = cv2.boxFilter(err, -1, (cw, ch), normalize=True)
    score[: int(H * 0.6) + ch // 2] = 0
    score[H - ch // 2 :] = 0
    score[:, : cw // 2] = 0
    score[:, W - cw // 2 :] = 0
    cy, cx = np.unravel_index(np.argmax(score), score.shape)
    y0, x0 = cy - ch // 2, cx - cw // 2

    def crop(im: np.ndarray) -> np.ndarray:
        c = im[y0 : y0 + ch, x0 : x0 + cw]
        return cv2.resize(c, (cw * zoom, ch * zoom), interpolation=cv2.INTER_NEAREST)

    def err_map(im: np.ndarray, ref: np.ndarray) -> np.ndarray:
        e = np.abs(crop(im).astype(np.float32) - crop(ref).astype(np.float32)).mean(2)
        return cv2.applyColorMap(np.clip(e * 6, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    e_rot = float(np.abs(crop(rot).astype(np.float32) - crop(truth_rot)).mean())
    e_full = float(np.abs(crop(full).astype(np.float32) - crop(truth)).mean())
    top = label_panels(
        [crop(truth), crop(rot), crop(full)],
        [f"Ground truth ({zoom}{TIMES} zoom)", "Rotation-only model", "Drift model (this pipeline)"],
        border=True,
        size=26,
    )
    bottom = label_panels(
        [colour_key(ch * zoom, cw * zoom), err_map(rot, truth_rot), err_map(full, truth)],
        ["Error scale", f"Error: mean {e_rot:.1f} levels", f"Error: mean {e_full:.1f} levels"],
        border=True,
        size=26,
    )
    return np.vstack([top, np.full((12, top.shape[1], 3), 255, np.uint8), bottom])


def colour_key(h: int, w: int) -> np.ndarray:
    """A horizontal inferno colour bar with its scale, for the error maps (amplified 6x)."""
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    x0, x1, y0, y1 = 24, w - 24, h // 2 - 26, h // 2 + 2
    ramp = np.tile(np.linspace(0, 255, x1 - x0).astype(np.uint8), (y1 - y0, 1))
    bar = cv2.cvtColor(cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    img.paste(Image.fromarray(bar), (x0, y0))
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#9a9a9a")
    f, fs = font(20), font(19)
    for v in (0, 10, 20, 30, 42):
        x = x0 + (x1 - x0 - 1) * v / 42.5
        draw.line((x, y1, x, y1 + 5), fill=MUTED)
        draw.text((x - 8, y1 + 8), f"{v}", fill=INK, font=fs)
    draw.text((x0, y1 + 40), "absolute error in 8-bit levels;", fill=MUTED, font=f)
    draw.text((x0, y1 + 66), "the colour saturates at 42", fill=MUTED, font=f)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def baseline_figure(opencv: np.ndarray, ours: np.ndarray, width: int = 880) -> np.ndarray:
    """OpenCV's stock stitcher next to this pipeline, same photos, same width."""

    def fit(im: np.ndarray) -> np.ndarray:
        return cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)

    a, b = fit(opencv), fit(ours)
    h = max(a.shape[0], b.shape[0])
    a = cv2.copyMakeBorder(a, 0, h - a.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    b = cv2.copyMakeBorder(b, 0, h - b.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return label_panels(
        [a, b],
        ["OpenCV's stock stitcher (cv2.Stitcher)", "This pipeline: full 360° equirect"],
        gap=16,
        border=True,
        size=36,
    )


CLOUD_DRIFT_DEG = 8.0  # how far the clouds move during the moving-cloud shoot


GHOST_LEVELS = 8.0  # a 3-degree sky patch further than this from every moment of the shoot is ghosted


def blend_ablation(work: Path) -> tuple[np.ndarray, dict]:
    """Seams and blending on a shoot where the clouds move between frames.

    The same photos and the same alignment, composited three ways: a feather blend (every photo
    averaged in, no seams), multi-band blending along naive nearest-centre seams, and the full
    graph-cut seams + multi-band. Moving clouds can't be aligned, so this is where seams matter.

    Scored against the sky as it was at each photo's moment: every 17-pixel (3 degree) patch of
    composited sky is compared with all 23 moments and keeps its best match. A patch taken whole
    from one photo matches its own moment; a ghost matches none."""
    from spherepano.pipeline import stitch

    base = work / "clouds"
    synthetic.write_shoot(str(base / "photos"), width=640, height=480, drift_m=DRIFT_M, cloud_drift_deg=CLOUD_DRIFT_DEG)
    photos = scan([str(base / "photos")]).sets[0].photos
    common = dict(width=2048, seam_width=2048, center="north", tone_balance=0.0, auto_exposure=False, planet=False)
    out = {}
    model = None
    for mode, kw in (
        ("feather", {"blend_mode": "feather"}),
        ("nearest", {"seam_mode": "nearest"}),
        ("graphcut", {}),
    ):
        res = stitch(photos, str(base / mode), Options(name=mode, **common, **kw), log=lambda _m: None)
        out[mode] = cv2.imread(res["outputs"]["panorama"])
        model = res["model"]
    assert model is not None
    shots = synthetic.plan_shots(drift_m=DRIFT_M)
    acc = synthetic.rotation_accuracy(model.rotations, model.level, shots)
    opt = Options(tone_balance=0.0, auto_exposure=False)
    scene = synthetic.Scene(seed=1)
    n = len(shots)
    H, W = out["graphcut"].shape[:2]
    lat = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    rows = (lat > 4.0) & (lat < evaluate.PHOTOGRAPHED_BELOW)  # photographed sky, above the horizon haze
    moments = [
        evaluate.truth_u8(scene, W, acc.frame, opt, cloud_shift=math.radians(CLOUD_DRIFT_DEG) * (i / (n - 1) - 0.5))
        for i in range(n)
    ]
    err = {k: evaluate.moment_error(out[k], moments, rows) for k in ("feather", "nearest", "graphcut")}
    stats = {
        k: {
            "moment_error_mean_levels": round(float(e.mean()), 2),
            "ghost_fraction": round(float((e > GHOST_LEVELS).mean()), 4),
        }
        for k, e in err.items()
    }
    for k, v in stats.items():
        print(f"  {k:9s} moment error {v['moment_error_mean_levels']:.2f} levels, ghosted {v['ghost_fraction']:.2%}")

    # the sky window where the two simpler composites ghost most and the graph cut least
    cw, ch, zoom = 150, 90, 3
    full = np.zeros((H, W), np.float32)
    full[rows] = err["feather"] + err["nearest"] - 2 * err["graphcut"]
    sc = cv2.boxFilter(full, -1, (cw, ch))
    r = np.flatnonzero(rows)
    sc[: r[0] + ch // 2], sc[r[-1] - ch // 2 :] = 0, 0
    sc[:, : cw // 2], sc[:, W - cw // 2 :] = 0, 0
    cy, cx = np.unravel_index(np.argmax(sc), sc.shape)
    y0, x0 = cy - ch // 2, cx - cw // 2

    def crop(im: np.ndarray, interp: int = cv2.INTER_CUBIC) -> np.ndarray:
        return cv2.resize(im[y0 : y0 + ch, x0 : x0 + cw], (cw * zoom, ch * zoom), interpolation=interp)

    # one mild contrast stretch for all three composites (from the whole photographed sky), so pale
    # cloud on pale sky reads at README size
    lo, hi = np.percentile(out["graphcut"][rows], 2), np.percentile(out["graphcut"][rows], 99.8)

    def stretch(im: np.ndarray) -> np.ndarray:
        return np.clip((im.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)

    def err_crop(k: str) -> np.ndarray:
        e = np.zeros((H, W), np.float32)
        e[rows] = err[k]
        e = crop(e, cv2.INTER_NEAREST)
        return cv2.applyColorMap(np.clip(e * 6, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    names = {
        "feather": "Feather blend, no seams",
        "nearest": "Multi-band, nearest-centre seams",
        "graphcut": "Graph-cut seams + multi-band",
    }
    keys = ("feather", "nearest", "graphcut")
    top = label_panels([stretch(crop(out[k])) for k in keys], [names[k] for k in keys], gap=12, border=True, size=24)
    bottom = label_panels(
        [err_crop(k) for k in keys],
        [f"Error vs. nearest moment ({stats[k]['ghost_fraction']:.1%} ghosted)" for k in keys],
        gap=12,
        border=True,
        size=24,
    )
    fig = np.vstack([top, np.full((12, top.shape[1], 3), 255, np.uint8), bottom])
    info = {
        "cloud_drift_deg": CLOUD_DRIFT_DEG,
        "ghost_threshold_levels": GHOST_LEVELS,
        "crop_xywh": [int(x0), int(y0), cw, ch],
        **stats,
    }
    return fig, info


def sky_view(equi: np.ndarray, size: int = 520) -> np.ndarray:
    """Looking straight up: the zenith in the middle, the horizon near the rim."""
    return little_planet(equi[::-1].copy(), size=size, fov_deg=200.0)


def fill_figure(work: Path) -> np.ndarray:
    """The zenith fill seen from below: the hole, the filled dome, and a set missing upper photos."""
    from spherepano.pipeline import stitch

    photos = scan([str(work / "photos")]).sets[0].photos
    common = dict(width=2048, seam_width=2048, center="north", planet=False)
    views = []
    for name, ph, kw in (
        ("hole", photos, {"fill_sky": False}),
        ("filled", photos, {}),
        ("partial", [p for p in photos if p.name not in {f"SYN_{i:04d}.JPG" for i in range(1, 6)}], {}),
    ):
        res = stitch(ph, str(work / "fill" / name), Options(name=name, **common, **kw), log=lambda _m: None)
        views.append(sky_view(cv2.imread(res["outputs"]["panorama"])))
    return label_panels(
        views,
        ["The hole the photos leave", "Filled from the sky prior", "5 upper photos removed, filled"],
        gap=12,
        border=True,
        size=22,
    )


def stitch_and_score(photos_dir: Path, out: Path, drift_m: float, parallax: bool) -> dict[str, float]:
    """Stitch a synthetic shoot the way ``demo`` does and score it against a fresh truth."""
    from spherepano.pipeline import stitch

    photos = scan([str(photos_dir)]).sets[0].photos
    opt = Options(
        width=2048,
        seam_width=2048,
        center="north",
        tone_balance=0.0,
        auto_exposure=False,
        parallax="auto" if parallax else False,
        planet=False,
        name="sweep",
    )
    res = stitch(photos, str(out), opt, log=lambda _m: None)
    shots = synthetic.plan_shots(drift_m=drift_m)
    acc = synthetic.rotation_accuracy(res["model"].rotations, res["model"].level, shots)
    truth = evaluate.truth_u8(synthetic.Scene(seed=1), res["width"], acc.frame, opt)
    sc = evaluate.score(cv2.imread(res["outputs"]["panorama"]), truth, acc)
    return {
        "drift_m": drift_m,
        "orientation_median_deg": round(acc.median_deg, 3),
        "psnr_ground_db": round(sc.psnr_ground, 1),
        "panorama": res["outputs"]["panorama"],
        "truth": truth,
    }


def drift_sweep(work: Path) -> list[dict]:
    rows = []
    for d in SWEEP_M:
        base = work / "sweep" / f"{d:g}"
        synthetic.write_shoot(str(base / "photos"), width=640, height=480, drift_m=d)
        rot = stitch_and_score(base / "photos", base / "rotation", d, parallax=False)
        full = stitch_and_score(base / "photos", base / "full", d, parallax=True)
        print(
            f"  drift {d:>4.1f} m: rotation-only {rot['orientation_median_deg']:.3f} deg {rot['psnr_ground_db']:.1f} dB"
            f" | full {full['orientation_median_deg']:.3f} deg {full['psnr_ground_db']:.1f} dB"
        )
        rows.append({"drift_m": d, "rotation_only": rot, "full": full})
    return rows


def sweep_svg(rows: list[dict]) -> str:
    """Two small panels sharing the x axis (drift): ground PSNR, and orientation error on a log scale."""
    W, H = 760, 318
    T, B, PW, GAP, L = 88, 46, 290, 90, 52
    ph = H - T - B
    xs = [r["drift_m"] for r in rows]
    xmax = max(xs) * 1.05

    def px(x0: float, v: float) -> float:
        return x0 + PW * v / xmax

    panels = [
        ("ground PSNR vs. truth (dB, higher is better)", "psnr_ground_db", 20.0, 40.0, False, "{:.1f} dB"),
        ("median orientation error (degrees, log)", "orientation_median_deg", 0.01, 1.0, True, "{:.3f}°"),
    ]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-labelledby="t d">',
        "<title id='t'>Stitch quality as the drone drifts between shots</title>",
        "<desc id='d'>"
        + "; ".join(
            f"drift {r['drift_m']:g} m: rotation-only {r['rotation_only']['psnr_ground_db']} dB, "
            f"{r['rotation_only']['orientation_median_deg']} deg; full {r['full']['psnr_ground_db']} dB, "
            f"{r['full']['orientation_median_deg']} deg"
            for r in rows
        )
        + "</desc>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{L}" y="20" font-size="14" font-weight="600" fill="{INK}">'
        "What drift does to a rotation-only stitch (synthetic shoot, 23 photos)</text>",
    ]
    for i, (c, name) in enumerate(((ORANGE, "rotation-only bundle adjustment"), (BLUE, "drift model (full pipeline)"))):
        xx = L + i * 270
        out.append(f'<line x1="{xx}" x2="{xx + 18}" y1="40" y2="40" stroke="{c}" stroke-width="2"/>')
        out.append(f'<circle cx="{xx + 9}" cy="40" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2"/>')
        out.append(f'<text x="{xx + 24}" y="44" font-size="12" fill="{INK}">{name}</text>')
    for k, (title, key, lo, hi, log, fmt) in enumerate(panels):
        x0 = L + k * (PW + GAP)

        def py(v: float, lo: float = lo, hi: float = hi, log: bool = log) -> float:
            v = min(max(v, lo), hi)
            f = (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) if log else (v - lo) / (hi - lo)
            return T + ph * (1 - f)

        out.append(f'<text x="{x0}" y="{T - 14}" font-size="12" fill="{MUTED}">{title}</text>')
        ticks = (0.01, 0.1, 1.0) if log else (20, 25, 30, 35, 40)
        for v in ticks:
            yy = py(v)
            out.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e6e6e6"/>')
            lab = f"{v:g}°" if log else f"{v:g}"
            out.append(
                f'<text x="{x0 - 8}" y="{yy + 4:.1f}" font-size="12" text-anchor="end" fill="{MUTED}">{lab}</text>'
            )
        for x in xs:
            out.append(
                f'<text x="{px(x0, x):.1f}" y="{T + ph + 18}" font-size="12" text-anchor="middle" fill="{MUTED}">'
                f"{x:g} m</text>"
            )
        out.append(
            f'<text x="{x0 + PW / 2:.1f}" y="{T + ph + 38}" font-size="12" text-anchor="middle" fill="{MUTED}">'
            "largest drift from the mean position</text>"
        )
        for c, series in ((ORANGE, "rotation_only"), (BLUE, "full")):
            pts = [(px(x0, r["drift_m"]), py(r[series][key])) for r in rows]
            out.append(
                f'<polyline fill="none" stroke="{c}" stroke-width="2" points="'
                + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
                + '"/>'
            )
            for (a, b), r in zip(pts, rows, strict=True):
                out.append(
                    f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2">'
                    f"<title>{r['drift_m']:g} m drift: {fmt.format(r[series][key])}</title></circle>"
                )
            a, b = pts[-1]
            out.append(
                f'<text x="{a - 8:.1f}" y="{b + (16 if (series == "rotation_only") != log else -10):.1f}" '
                f'font-size="12" text-anchor="end" fill="{INK}">{fmt.format(rows[-1][series][key])}</text>'
            )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "spherepano-figures"))
    args = ap.parse_args()
    work = Path(args.work)
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli_main(["demo", "--out", str(work), "--compare", "--drift", str(DRIFT_M)])
    log = buf.getvalue()
    print(log)
    if rc:
        raise SystemExit(rc)
    st = work / "stitched"
    pano = cv2.imread(str(st / "synthetic_360_2048x1024.jpg"))
    truth = cv2.imread(str(st / "synthetic_ground_truth.jpg"))
    seams = cv2.imread(str(st / "synthetic_seams.jpg"))
    print("\nWriting figures:")
    DOCS.mkdir(exist_ok=True)
    save_jpg(DOCS / "synthetic-equirect.jpg", pano, 1800)
    save_jpg(DOCS / "synthetic-ground-truth.jpg", truth, 1800)
    save_jpg(DOCS / "synthetic-planet.jpg", little_planet(pano, size=960), q=90)
    save_jpg(DOCS / "seams.jpg", seams, 1800)
    save_jpg(DOCS / "matches.jpg", matches_figure(work / "photos", 9, 10), q=90)
    cvst = cv2.imread(str(work / "compare" / "opencv" / "opencv_stitcher.jpg"))
    if cvst is not None:
        save_jpg(DOCS / "opencv-baseline.jpg", baseline_figure(cvst, pano), q=88)

    shots = synthetic.plan_shots(drift_m=DRIFT_M)
    report = json.loads((st / "synthetic_report.json").read_text())
    prior, solved = per_photo_errors(report, shots)
    svg = DOCS / "orientation-error.svg"
    svg.write_text(error_svg(prior, solved, list(synthetic.DEFAULT_ROWS)))
    print(f"  {svg.relative_to(DOCS.parent)}")

    # the numbers quoted in docs/synthetic-results.md, recomputed from the saved outputs
    results = {"drift_m": DRIFT_M, "variants": {}}
    for key, path in (
        ("full", st / "synthetic_report.json"),
        ("rotation_only", work / "compare" / "rotation" / "rotation_report.json"),
        ("gimbal_only", work / "compare" / "prior" / "prior_report.json"),
        ("nearest_seams", work / "compare" / "nearest" / "nearest_report.json"),
        ("feather_blend", work / "compare" / "feather" / "feather_report.json"),
    ):
        rep = json.loads(path.read_text())
        rots = [np.array(R) for R in rep["alignment"]["rotations"]]
        acc = synthetic.rotation_accuracy(rots, np.array(rep["alignment"]["level"]), shots)
        img = cv2.imread(str(path.parent / rep["result"]["outputs"]["panorama"]))
        # truth rendered fresh in this variant's own frame (it differs by a gauge rotation), exactly
        # as the demo scores it; the saved truth JPEG has its own compression error
        opt = Options(tone_balance=0.0, auto_exposure=False)
        t = evaluate.truth_u8(synthetic.Scene(seed=1), img.shape[1], acc.frame, opt)
        sc = evaluate.score(img, t, acc)
        results["variants"][key] = {
            "orientation_median_deg": round(acc.median_deg, 3),
            "orientation_max_deg": round(acc.max_deg, 3),
            "psnr_photographed_db": round(sc.psnr_photographed, 1),
            "psnr_ground_db": round(sc.psnr_ground, 1),
            "reprojection_median_px": (
                round(rep["result"]["alignment"]["median_px"], 2) if "median_px" in rep["result"]["alignment"] else None
            ),
            "parallax_model": rep["result"]["parallax_model"],
        }
    cvst_path = work / "compare" / "opencv" / "opencv_stitcher.jpg"
    if cvst_path.exists():
        im = cv2.imread(str(cvst_path))
        results["opencv_stitcher"] = {
            "width": im.shape[1],
            "height": im.shape[0],
            "empty_fraction": evaluate.empty_fraction(im),
        }
    print("\nDrift sweep (rotation-only vs. full pipeline):")
    sweep = drift_sweep(work)
    (DOCS / "drift-sweep.svg").write_text(sweep_svg(sweep))
    print("  docs/drift-sweep.svg")
    worst = sweep[-1]
    save_jpg(
        DOCS / "drift-crop.jpg",
        drift_crop(
            worst["full"]["truth"],
            cv2.imread(worst["rotation_only"]["panorama"]),
            cv2.imread(worst["full"]["panorama"]),
            worst["rotation_only"]["truth"],
        ),
        q=92,
    )
    results["drift_sweep"] = [
        {
            "drift_m": r["drift_m"],
            **{
                k: {m: r[k][m] for m in ("orientation_median_deg", "psnr_ground_db")} for k in ("rotation_only", "full")
            },
        }
        for r in sweep
    ]
    print("\nZenith fill:")
    save_jpg(DOCS / "fill.jpg", fill_figure(work), q=90)
    print("\nSeams and blending with moving clouds:")
    fig, info = blend_ablation(work)
    save_jpg(DOCS / "blend-ablation.jpg", fig, q=90)
    results["blend_ablation"] = info
    (DOCS / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print("  docs/results.json")
    # the sample report (docs/demo-report.txt): the "Results" block of this very run
    block = log[log.index("Results (full pipeline)") :].split("\n\n")[0]
    (DOCS / "demo-report.txt").write_text(block.rstrip() + "\n")
    print("  docs/demo-report.txt")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
