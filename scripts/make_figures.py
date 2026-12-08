"""Regenerate the README figures in docs/ from a fresh synthetic demo run.

    uv run python scripts/make_figures.py [--work /tmp/spherepano-figures]

Runs ``sphere-pano demo --compare`` (synthetic data only, nothing personal), then writes:

  docs/synthetic-equirect.jpg      the stitched panorama
  docs/synthetic-ground-truth.jpg  the scene rendered directly, in the same frame and tone curve
  docs/synthetic-planet.jpg        little-planet render
  docs/seams.jpg                   graph-cut seams: each photo's region tinted, seams in white
  docs/matches.jpg                 RootSIFT + MAGSAC++ inliers between two neighbouring frames
  docs/drift-crop.jpg              ground detail: truth | rotation-only stitch | drift model
  docs/orientation-error.svg       per-photo orientation error, gimbal angles vs. solved
  docs/results.json                the numbers quoted in the README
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
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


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


def label_panels(panels: list[np.ndarray], titles: list[str], gap: int = 8) -> np.ndarray:
    """Panels side by side on white, each with a caption above."""
    h = max(p.shape[0] for p in panels)
    cap = 34
    W = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    canvas = Image.new("RGB", (W, h + cap), "white")
    draw = ImageDraw.Draw(canvas)
    f = font(19)
    x = 0
    for p, t in zip(panels, titles, strict=True):
        canvas.paste(Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)), (x, cap))
        draw.text((x + 2, 7), t, fill=INK, font=f)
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
        out.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{v:g}°</text>')
    # pitch-row groups along the bottom
    k = 0
    for pitch, count in rows:
        x0, x1 = x(k) - pw / n / 2 + 3, x(k + count - 1) + pw / n / 2 - 3
        out.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{T + ph + 10}" y2="{T + ph + 10}" stroke="#bdbdbd"/>')
        label = "nadir" if pitch <= -89 else f"{pitch:+.0f}° row"
        out.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{T + ph + 26}" font-size="11" text-anchor="middle" '
            f'fill="{MUTED}">{label}</text>'
        )
        k += count
    out.append(
        f'<text x="{L + pw / 2:.1f}" y="{H - 8}" font-size="11" text-anchor="middle" fill="{MUTED}">'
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
    rng = np.random.default_rng(0)
    sel = rng.choice(len(pa), min(90, len(pa)), replace=False)
    over = canvas.copy()
    for k in sel:
        p = (round(pa[k, 0]), round(pa[k, 1]))
        q = (round(pb[k, 0] + w + gap), round(pb[k, 1]))
        cv2.line(over, p, q, (60, 220, 255), 1, cv2.LINE_AA)
        cv2.circle(over, p, 3, (60, 220, 255), -1, cv2.LINE_AA)
        cv2.circle(over, q, 3, (60, 220, 255), -1, cv2.LINE_AA)
    canvas = cv2.addWeighted(over, 0.85, canvas, 0.15, 0)
    title = f"{len(pa)} inlier matches between photos {a + 1} and {b + 1} (90 drawn)"
    return label_panels([canvas], [title])


def drift_crop(truth: np.ndarray, rot: np.ndarray, full: np.ndarray, zoom: int = 3) -> np.ndarray:
    """Find the ground window where the rotation-only stitch differs most from the truth."""
    H, W = truth.shape[:2]
    err = np.abs(rot.astype(np.float32) - truth.astype(np.float32)).mean(2)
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

    def err_map(im: np.ndarray) -> np.ndarray:
        e = np.abs(crop(im).astype(np.float32) - crop(truth).astype(np.float32)).mean(2)
        return cv2.applyColorMap(np.clip(e * 6, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    e_rot, e_full = (float(np.abs(c.astype(np.float32) - crop(truth)).mean()) for c in (crop(rot), crop(full)))
    top = label_panels([crop(truth), crop(rot), crop(full)], ["ground truth", "rotation-only model", "drift model"])
    blank = np.full_like(crop(truth), 255)
    bottom = label_panels(
        [blank, err_map(rot), err_map(full)],
        ["", f"error x6 (mean {e_rot:.1f} levels)", f"error x6 (mean {e_full:.1f} levels)"],
    )
    return np.vstack([top, np.full((10, top.shape[1], 3), 255, np.uint8), bottom])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "spherepano-figures"))
    args = ap.parse_args()
    work = Path(args.work)
    rc = cli_main(["demo", "--out", str(work), "--compare", "--drift", str(DRIFT_M)])
    if rc:
        raise SystemExit(rc)
    st = work / "stitched"
    pano = cv2.imread(str(st / "synthetic_360_2048x1024.jpg"))
    truth = cv2.imread(str(st / "synthetic_ground_truth.jpg"))
    rot = cv2.imread(str(work / "compare" / "rotation" / "rotation_360_2048x1024.jpg"))
    seams = cv2.imread(str(st / "synthetic_seams.jpg"))
    print("\nWriting figures:")
    DOCS.mkdir(exist_ok=True)
    save_jpg(DOCS / "synthetic-equirect.jpg", pano, 1800)
    save_jpg(DOCS / "synthetic-ground-truth.jpg", truth, 1800)
    save_jpg(DOCS / "synthetic-planet.jpg", little_planet(pano, size=960), q=90)
    save_jpg(DOCS / "seams.jpg", seams, 1800)
    save_jpg(DOCS / "matches.jpg", matches_figure(work / "photos", 9, 10), q=90)
    save_jpg(DOCS / "drift-crop.jpg", drift_crop(truth, rot, pano), q=92)

    shots = synthetic.plan_shots(drift_m=DRIFT_M)
    report = json.loads((st / "synthetic_report.json").read_text())
    prior, solved = per_photo_errors(report, shots)
    svg = DOCS / "orientation-error.svg"
    svg.write_text(error_svg(prior, solved, list(synthetic.DEFAULT_ROWS)))
    print(f"  {svg.relative_to(DOCS.parent)}")

    # the numbers quoted in the README, recomputed from the saved outputs
    results = {"drift_m": DRIFT_M, "variants": {}}
    for key, path in (
        ("full", st / "synthetic_report.json"),
        ("rotation_only", work / "compare" / "rotation" / "rotation_report.json"),
        ("gimbal_only", work / "compare" / "prior" / "prior_report.json"),
    ):
        rep = json.loads(path.read_text())
        rots = [np.array(R) for R in rep["alignment"]["rotations"]]
        acc = synthetic.rotation_accuracy(rots, np.array(rep["alignment"]["level"]), shots)
        img = cv2.imread(str(path.parent / rep["result"]["outputs"]["panorama"]))
        t = truth if key == "full" else None
        if t is None:  # truth in this variant's own frame (it differs by a gauge rotation)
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
    (DOCS / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    print("  docs/results.json")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
