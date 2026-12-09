"""Make the real-material figures in docs/ from a `sphere-pano real` run.

    uv run sphere-pano fetch
    uv run sphere-pano real --compare --parallax-test --results docs/real-results.json
    uv run python scripts/make_real_figures.py [--out real-output]

Every input here is real photography: the derived shot sets that `sphere-pano real` cuts from
three CC0 drone spheres on Wikimedia Commons (see SOURCES.md), and this pipeline's stitches of
them. Nothing is retouched. Error maps compare each stitch with the source panorama rendered in
that stitch's own solved frame, through the same tone curve, so a global rotation of the whole
stitch is not counted as error.

Writes (all names start with the scene key, or `real-` when a figure uses several scenes):

  docs/eyrieux-360.jpg              Eyrieux stitch, 4096 x 2048, for the viewer and the hero
  docs/crotte-360.jpg               Crotte stitch, 2048 x 1024
  docs/lac-grand-desert-360.jpg     Lac Grand Desert stitch, 2048 x 1024
  docs/real-planets.jpg             little planets of all three stitches
  docs/real-matches.jpg             RootSIFT + MAGSAC++ inliers between two real neighbouring frames
  docs/real-orientation.svg         per-frame orientation error, gimbal angles vs. solved, 3 scenes
  docs/eyrieux-alignment.jpg        gimbal angles only vs. bundle adjusted, matched crops + errors
  docs/eyrieux-exposure.jpg         no exposure compensation vs. full pipeline: banding, fixed
  docs/eyrieux-parallax.jpg         simulated low-altitude drift: rotation-only vs. drift model
  docs/real-limits.jpg              where matching runs short: the lake frame and a sky frame
  docs/eyrieux-zenith.jpg           the top of the sphere: what the photos cover, what is filled
  docs/eyrieux-opencv.jpg           OpenCV's stock cv2.Stitcher on the same frames vs. this pipeline
  docs/lac-grand-desert-fold.jpg    a real bug this data found (lens-distortion fold), before and after

The "before" stitch for the last figure is made here, by re-running the Lac Grand Desert full
pipeline with the fix in `geometry.cam_to_pixel` switched off (`distortion_ok` patched to accept
everything). It is cached in real-output/lac-grand-desert/before-fold-fix/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import BLUE, INK, MUTED, ORANGE, TIMES, colour_key, font, label_panels, save_jpg

from spherepano import derive, synthetic
from spherepano.derive import DeriveSettings, Source
from spherepano.features import detect, match_pair
from spherepano.materials import MATERIALS
from spherepano.metadata import default_focal_px, scan
from spherepano.output import little_planet
from spherepano.pipeline import Options
from spherepano.real import reference_u8

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SCENES = ("eyrieux", "crotte", "lac-grand-desert")
NICE = {"eyrieux": "Eyrieux", "crotte": "Vallée de la Crotte", "lac-grand-desert": "Lac Grand Desert"}
# the options `sphere-pano real` scores with (no tone balance, no auto exposure)
OPT = Options(width=4096, center="north", tone_balance=0.0, auto_exposure=False)


class Scene:
    """One scene's run: source, derived set and the stitches, loaded lazily."""

    def __init__(self, out: Path, key: str, results: dict) -> None:
        self.key, self.out = key, out / key
        self.res = results["scenes"][key]
        self.src = Source.load(str(ROOT / "materials" / f"{key}.jpg"), title=MATERIALS[key].title)
        self.shots, _ = derive.read_truth(str(self.out / "photos"))
        self.settings = DeriveSettings(photo_width=self.res["derived_set"]["photo_size"][0], seed=7)

    def variant(self, rel: str, name: str, shots_dir: str = "photos") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(stitch, reference in its frame, frame) for the stitch written to ``rel/<name>_...``."""
        d = self.out / rel
        rep = json.loads((d / f"{name}_report.json").read_text())
        shots, _ = derive.read_truth(str(self.out / shots_dir))
        by_name = {s.name: s for s in shots}
        ordered = [by_name[n] for n in rep["result"]["photos"]]
        rots = [np.array(R) for R in rep["alignment"]["rotations"]]
        acc = synthetic.rotation_accuracy(rots, np.array(rep["alignment"]["level"]), ordered)  # type: ignore[arg-type]
        img = cv2.imread(str(d / rep["result"]["outputs"]["panorama"]))
        return img, reference_u8(self.src, img.shape[1], acc.frame, OPT), acc.frame


def pick_window(err: np.ndarray, valid: np.ndarray, cw: int, ch: int, lat_band: tuple[float, float]) -> tuple[int, int]:
    """Top-left corner of the cw x ch window with the largest mean error inside a latitude band."""
    H, W = err.shape
    lat = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    e = np.where(valid, err, 0).astype(np.float32)
    e[(lat > lat_band[1]) | (lat < lat_band[0])] = 0
    score = cv2.boxFilter(e, -1, (cw, ch), normalize=True)
    score[: ch // 2] = 0
    score[H - ch // 2 :] = 0
    score[:, : cw // 2] = 0
    score[:, W - cw // 2 :] = 0
    cy, cx = np.unravel_index(int(np.argmax(score)), score.shape)
    return int(cy - ch // 2), int(cx - cw // 2)


def abs_err(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(2)


def crop_figure(
    ref: np.ndarray,
    panels: list[tuple[np.ndarray, np.ndarray, str]],
    y0: int,
    x0: int,
    cw: int,
    ch: int,
    zoom: float,
    ref_title: str,
    amp: float = 6.0,
) -> np.ndarray:
    """Source crop, then each stitch's crop; under them a colour key and each stitch's error map."""
    size = (round(cw * zoom), round(ch * zoom))
    interp = cv2.INTER_NEAREST if zoom >= 2 else cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR

    def crop(im: np.ndarray) -> np.ndarray:
        return cv2.resize(im[y0 : y0 + ch, x0 : x0 + cw], size, interpolation=interp)

    tops, titles, bots, btitles = [crop(ref)], [ref_title], [colour_key(*size[::-1])], ["Error scale"]
    for img, own_ref, title in panels:
        e = abs_err(img[y0 : y0 + ch, x0 : x0 + cw], own_ref[y0 : y0 + ch, x0 : x0 + cw])
        tops.append(crop(img))
        titles.append(title)
        em = cv2.applyColorMap(np.clip(e * amp, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        bots.append(cv2.resize(em, size, interpolation=interp))
        btitles.append(f"Error vs. source: mean {e.mean():.1f} levels")
    top = label_panels(tops, titles, border=True, size=24)
    bottom = label_panels(bots, btitles, border=True, size=24)
    return np.vstack([top, np.full((12, top.shape[1], 3), 255, np.uint8), bottom])


def inliers(photos: list, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    pa_, pb_ = photos[a], photos[b]
    ia, ib = cv2.imread(pa_.path, cv2.IMREAD_GRAYSCALE), cv2.imread(pb_.path, cv2.IMREAD_GRAYSCALE)
    fa, fb = detect(ia), detect(ib)
    w, h = pa_.width, pa_.height
    r = match_pair(fa, fb, pa_.rotation(), pb_.rotation(), default_focal_px(pa_), w, h, guide_px=0.16 * w)
    if r is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return r


def matches_figure(sc: Scene, a: int, b: int, n_draw: int = 120) -> tuple[np.ndarray, int]:
    photos = scan([str(sc.out / "photos")]).sets[0].photos
    pa, pb = inliers(photos, a, b)
    ia, ib = cv2.imread(photos[a].path), cv2.imread(photos[b].path)
    h, w = ia.shape[:2]
    gap = 16
    canvas = np.full((h, 2 * w + gap, 3), 255, np.uint8)
    canvas[:, :w], canvas[:, w + gap :] = ia, ib
    # colour each inlier by how well one homography (a pure rotation, lens distortion ignored)
    # explains it: green under 1 px, amber 1-2 px, red beyond
    Hm, _ = cv2.findHomography(pa.astype(np.float32), pb.astype(np.float32), 0)
    proj = cv2.perspectiveTransform(pa.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(-1, 2)
    resid = np.linalg.norm(proj - pb, axis=1)
    colours = {"under 1 px": (90, 200, 40), "1-2 px": (30, 170, 250), "over 2 px": (60, 60, 230)}
    bins = np.digitize(resid, [1.0, 2.0])
    sel = np.random.default_rng(0).choice(len(pa), min(n_draw, len(pa)), replace=False)
    over = canvas.copy()
    for k in sel:
        c = list(colours.values())[bins[k]]
        p = (round(pa[k, 0]), round(pa[k, 1]))
        q = (round(pb[k, 0] + w + gap), round(pb[k, 1]))
        cv2.line(over, p, q, c, 2, cv2.LINE_AA)
        cv2.circle(over, p, 4, c, -1, cv2.LINE_AA)
        cv2.circle(over, q, 4, c, -1, cv2.LINE_AA)
    canvas = cv2.addWeighted(over, 0.9, canvas, 0.1, 0)
    leg = Image.new("RGB", (canvas.shape[1], 52), "white")
    dr = ImageDraw.Draw(leg)
    f = font(28)
    x = 12
    dr.text((x, 10), "residual to one homography:", fill=MUTED, font=f)
    x += round(dr.textlength("residual to one homography:", font=f)) + 18
    for i, (name, (bb, gg, rr)) in enumerate(colours.items()):
        pct = 100 * float((bins == i).mean())
        dr.line((x, 27, x + 30, 27), fill=(rr, gg, bb), width=5)
        label = f"{name} ({pct:.0f}% of all)"
        dr.text((x + 38, 10), label, fill=INK, font=f)
        x += 38 + round(dr.textlength(label, font=f)) + 28
    canvas = np.vstack([canvas, cv2.cvtColor(np.asarray(leg), cv2.COLOR_RGB2BGR)])
    pitch = sc.shots[a].pitch
    title = (
        f"{NICE[sc.key]}, derived frames {a + 1} and {b + 1} ({pitch:+.0f}° row): "
        f"{len(pa):,} inlier matches, {min(n_draw, len(pa))} drawn"
    )
    return label_panels([canvas], [title], size=32), len(pa)


def inlier_dots(sc: Scene, k: int, left: int, right: int, label: str) -> tuple[np.ndarray, str]:
    """Frame k with the inliers it keeps against its two ring neighbours."""
    photos = scan([str(sc.out / "photos")]).sets[0].photos
    img = cv2.imread(photos[k].path)
    dim = cv2.addWeighted(img, 0.75, np.full_like(img, 255), 0.25, 0)
    pts = []
    for j in (left, right):
        pa, _ = inliers(photos, k, j)
        pts.append(pa)
    allp = np.vstack(pts)
    for x, y in allp:
        cv2.circle(dim, (round(x), round(y)), 5, (40, 200, 255), -1, cv2.LINE_AA)
        cv2.circle(dim, (round(x), round(y)), 5, (30, 30, 30), 1, cv2.LINE_AA)
    row = next(p for p in sc.res["per_photo"] if p["name"] == photos[k].name)
    title = f"{label}: {len(allp):,} inliers, {100 * row['low_texture_fraction']:.0f}% texture-free"
    return dim, title


def orientation_svg(results: dict) -> str:
    """Per-frame orientation error on a log scale, gimbal angles vs. solved, grouped by scene."""
    rows = [(k, p) for k in SCENES for p in results["scenes"][k]["per_photo"]]
    n = len(rows)
    W, H, L, R, T, B = 760, 330, 64, 16, 62, 64
    pw, ph = W - L - R, H - T - B
    lo, hi = 0.005, 10.0

    def y(v: float) -> float:
        v = min(max(v, lo), hi)
        return T + ph * (1 - (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)))

    def x(k: int) -> float:
        return L + pw * (k + 0.5) / n

    prior = np.array([p["gimbal_error_deg"] for _, p in rows])
    solved = np.array([p["orientation_error_deg"] for _, p in rows])
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" aria-labelledby="t d">',
        "<title id='t'>Orientation error per derived frame, three real scenes</title>",
        f"<desc id='d'>Gimbal angles: median {np.median(prior):.2f} degrees. After bundle adjustment: median "
        f"{np.median(solved):.3f} degrees, worst {solved.max():.3f} degrees, over {n} frames cut from three CC0 "
        "drone panoramas.</desc>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{L}" y="20" font-size="14" font-weight="600" fill="{INK}">'
        "Orientation error per frame, real derived sets (degrees, log scale)</text>",
    ]
    for v in (0.01, 0.1, 1.0, 10.0):
        yy = y(v)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#e6e6e6" stroke-width="1"/>')
        out.append(f'<text x="{L - 8}" y="{yy + 4:.1f}" font-size="12" text-anchor="end" fill="{MUTED}">{v:g}°</text>')
    k = 0
    for key in SCENES:
        count = len(results["scenes"][key]["per_photo"])
        x0, x1 = x(k) - pw / n / 2 + 3, x(k + count - 1) + pw / n / 2 - 3
        out.append(f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{T + ph + 10}" y2="{T + ph + 10}" stroke="#bdbdbd"/>')
        out.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{T + ph + 26}" font-size="12" text-anchor="middle" '
            f'fill="{MUTED}">{NICE[key]}</text>'
        )
        k += count
    out.append(
        f'<text x="{L + pw / 2:.1f}" y="{H - 10}" font-size="12" text-anchor="middle" fill="{MUTED}">'
        "frame (25 per scene, in ring order: +10°, -25°, -60°, nadir)</text>"
    )
    for i, (key, p) in enumerate(rows):
        out.append(
            f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(prior[i]):.1f}" y2="{y(solved[i]):.1f}" '
            'stroke="#d0d0d0" stroke-width="1"/>'
        )
        for v, c, name in ((prior[i], ORANGE, "gimbal angles"), (solved[i], BLUE, "bundle adjusted")):
            out.append(
                f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="3.6" fill="{c}" stroke="#ffffff" stroke-width="1.5">'
                f"<title>{NICE[key]} {p['name']}, {name}: {v:.3f}°</title></circle>"
            )
    for i, (c, name, med) in enumerate(
        ((ORANGE, "gimbal angles", np.median(prior)), (BLUE, "after bundle adjustment", np.median(solved)))
    ):
        xx = L + i * 230
        med_txt = f"{med:.3g}" if med >= 1 else f"{med:.2g}"
        out.append(f'<circle cx="{xx + 5}" cy="40" r="5" fill="{c}"/>')
        out.append(
            f'<text x="{xx + 15}" y="44" font-size="12" fill="{INK}">{name} '
            f'<tspan fill="{MUTED}">(median {med_txt}°)</tspan></text>'
        )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def zenith_figure(sc: Scene, pano: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Top half of the stitch with the edge of what the derived frames photographed marked."""
    H, W = pano.shape[:2]
    cov = derive.coverage_mask(sc.shots, sc.settings, W, frame=frame)
    top = pano[: H // 2].copy()
    edge = cv2.morphologyEx(cov[: H // 2].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
    # dashed: every other 24 px run of columns
    dash = ((np.arange(W) // 24) % 2 == 0)[None, :]
    top[edge & dash] = (255, 255, 255)
    top = cv2.resize(top, (1600, 400), interpolation=cv2.INTER_AREA)
    img = Image.fromarray(cv2.cvtColor(top, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(img)
    f = font(24)
    lat = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    top_lat = float(np.median([lat[np.argmax(cov[:, c])] for c in range(0, W, 16) if cov[:, c].any()]))
    for txt, yy in (("filled from the sky prior (no photo looked here)", 24), ("photographed", 330)):
        tw = dr.textlength(txt, font=f)
        dr.rectangle((14, yy - 4, 14 + tw + 16, yy + 30), fill=(20, 20, 20))
        dr.text((22, yy), txt, fill="white", font=f)
    out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return label_panels(
        [out],
        [f"{NICE[sc.key]}, top half of the stitch: the frames reach about +{top_lat:.0f}° (dashed line)"],
        size=26,
    )


def diverging(stops: np.ndarray, lim: float = 0.5) -> np.ndarray:
    """Blue (darker than the source) - white - orange (brighter), saturating at +-lim stops. BGR."""
    t = np.clip(stops / lim, -1, 1)[..., None]
    white = np.array([247, 247, 247], np.float32)
    blue = np.array([172, 102, 33], np.float32)  # #2166ac
    orange = np.array([10, 110, 230], np.float32)  # #e66e0a
    out = np.where(t < 0, white + (blue - white) * (-t), white + (orange - white) * t)
    return out.astype(np.uint8)


def brightness_stops(img: np.ndarray, ref: np.ndarray, sigma: float = 6.0) -> np.ndarray:
    """Local brightness of a stitch relative to the source, in stops (log2 of linear luminance)."""

    def lum(x: np.ndarray) -> np.ndarray:
        lin = (x.astype(np.float32) / 255.0) ** 2.2
        y = 0.114 * lin[..., 0] + 0.587 * lin[..., 1] + 0.299 * lin[..., 2]
        return cv2.GaussianBlur(y, (0, 0), sigma) + 1e-4

    return np.log2(lum(img) / lum(ref))


def exposure_figure(
    sc: Scene, n_img: np.ndarray, n_ref: np.ndarray, n_frame: np.ndarray, f_img: np.ndarray, f_ref: np.ndarray,
    f_frame: np.ndarray, titles: tuple[str, str],
) -> np.ndarray:  # fmt: skip
    """The no-compensation stitch, then each stitch's brightness relative to the source, 360 deg wide.

    Banding is a low-frequency error: invisible in a small crop, obvious as a patchwork of
    photo-shaped tiles once brightness is compared with the source across the whole ring."""
    H, W = n_img.shape[:2]
    lat = 90.0 - (np.arange(H) + 0.5) / H * 180.0
    rows = (lat < 30) & (lat > -70)
    y0, y1 = int(np.argmax(rows)), int(len(rows) - np.argmax(rows[::-1]))
    width = 1600
    size = (width, round((y1 - y0) * width / W))

    def strip(im: np.ndarray) -> np.ndarray:
        return cv2.resize(im[y0:y1], size, interpolation=cv2.INTER_AREA)

    def ratio_map(img: np.ndarray, ref: np.ndarray, frame: np.ndarray) -> tuple[np.ndarray, float]:
        st = brightness_stops(img, ref)
        cov = derive.coverage_mask(sc.shots, sc.settings, W, frame=frame)
        m = diverging(st)
        m[~cov] = (200, 200, 200)
        inner = cov & (lat[:, None] < 30) & (lat[:, None] > -70)
        spread = float(np.percentile(np.abs(st[inner]), 90))
        return strip(m), spread

    nm, n_spread = ratio_map(n_img, n_ref, n_frame)
    fm, f_spread = ratio_map(f_img, f_ref, f_frame)
    panels = [strip(n_img), nm, fm]
    ptitles = [
        f"{titles[0]}: the stitch, +30° to -70°, all 360°",
        f"{titles[0]}: brightness vs. source (90% of pixels within {n_spread:.2f} stops)",
        f"{titles[1]}: brightness vs. source (90% within {f_spread:.2f} stops)",
    ]
    out = [label_panels([p], [t], border=True, size=26) for p, t in zip(panels, ptitles, strict=True)]
    # legend: the colour ramp in stops
    leg = Image.new("RGB", (width, 70), "white")
    dr = ImageDraw.Draw(leg)
    f = font(22)
    x0, x1 = 300, 900
    ramp = diverging(np.tile(np.linspace(-0.5, 0.5, x1 - x0, dtype=np.float32), (22, 1)))
    leg.paste(Image.fromarray(cv2.cvtColor(ramp, cv2.COLOR_BGR2RGB)), (x0, 10))
    dr.rectangle((x0, 10, x1 - 1, 31), outline="#9a9a9a")
    for v in (-0.5, -0.25, 0.0, 0.25, 0.5):
        x = x0 + (x1 - x0 - 1) * (v + 0.5)
        dr.line((x, 32, x, 37), fill=MUTED)
        dr.text((x - 18, 40), f"{v:+.2f}" if v else "0", fill=INK, font=f)
    dr.text((12, 10), "darker than source", fill=MUTED, font=f)
    dr.text((x1 + 14, 10), "brighter (stops)    grey: not photographed", fill=MUTED, font=f)
    gap = np.full((10, width + 2, 3), 255, np.uint8)
    blocks = []
    for b in out:
        b = cv2.copyMakeBorder(b, 0, 0, 0, width + 2 - b.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        blocks += [b, gap]
    legend = cv2.copyMakeBorder(
        cv2.cvtColor(np.asarray(leg), cv2.COLOR_RGB2BGR), 0, 0, 0, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    return np.vstack([*blocks, legend])


def before_fold_fix(sc: Scene) -> tuple[np.ndarray, np.ndarray, float]:
    """Stitch the scene again without the distortion-fold check, as the pipeline did before the fix.

    Returns (stitch, reference in its frame, PSNR against the source in the scored region)."""
    from dataclasses import replace

    from spherepano import geometry
    from spherepano.pipeline import stitch
    from spherepano.real import score_pair, scored_mask

    name = f"{sc.key}_beforefix"
    d = sc.out / "before-fold-fix"
    if not (d / f"{name}_report.json").exists():
        photos = scan([str(sc.out / "photos")]).sets[0].photos
        opt = replace(OPT, width=4096, seam_width=3072, planet=False, name=name)
        keep = geometry.distortion_ok
        geometry.distortion_ok = lambda xu, *a: np.ones(np.shape(xu), bool)  # type: ignore[assignment]
        try:
            stitch(photos, str(d), opt, log=lambda _m: None)
        finally:
            geometry.distortion_ok = keep  # type: ignore[assignment]
    img, ref, frame = sc.variant("before-fold-fix", name)
    cov = derive.coverage_mask(sc.shots, sc.settings, img.shape[1], frame=frame)
    return img, ref, score_pair(img, ref, scored_mask(cov))["psnr_db"]


def opencv_figure(opencv: np.ndarray, ours: np.ndarray, width: int = 880) -> np.ndarray:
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
        size=32,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "real-output"), help="the folder `sphere-pano real` wrote to")
    ap.add_argument("--results", default=str(DOCS / "real-results.json"))
    a = ap.parse_args()
    out = Path(a.out)
    results = json.loads(Path(a.results).read_text())
    DOCS.mkdir(exist_ok=True)
    print("real-material figures:")
    scenes = {k: Scene(out, k, results) for k in SCENES}

    # the stitches themselves, and their little planets
    planets, ptitles = [], []
    fulls: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, sc in scenes.items():
        fulls[key] = sc.variant("stitched", key)
        pano = fulls[key][0]
        save_jpg(DOCS / f"{key}-360.jpg", pano, width=4096 if key == "eyrieux" else 2048, q=84)
        planets.append(cv2.resize(little_planet(pano, size=1200), (600, 600), interpolation=cv2.INTER_AREA))
        v = sc.res["variants"]["full"]
        ptitles.append(f"{NICE[key]}  ({v['psnr_db']:.1f} dB, {v['orientation_median_deg']:.3f}°)")
    save_jpg(DOCS / "real-planets.jpg", label_panels(planets, ptitles, gap=10, size=21), q=86)

    # matching on real frames, and per-frame orientation error
    eyr = scenes["eyrieux"]
    fig, _n = matches_figure(eyr, 9, 10)
    save_jpg(DOCS / "real-matches.jpg", fig, width=1600, q=86)
    svg = DOCS / "real-orientation.svg"
    svg.write_text(orientation_svg(results))
    print(f"  {svg.relative_to(ROOT)}")

    # gimbal angles only vs. bundle adjusted: matched crops on the village
    pano, ref, _ = fulls["eyrieux"]
    g_img, g_ref, _ = eyr.variant("compare/gimbal_only", "eyrieux_gimbal")
    valid = np.ones(pano.shape[:2], bool)
    y0, x0 = pick_window(abs_err(g_img, g_ref), valid, 360, 200, (-60, -5))
    v = eyr.res["variants"]
    fig = crop_figure(
        ref,
        [
            (g_img, g_ref, f"Gimbal angles only ({v['gimbal_only']['orientation_median_deg']:.2f}° median error)"),
            (pano, ref, f"Bundle adjusted ({v['full']['orientation_median_deg']:.3f}°)"),
        ],
        y0, x0, 360, 200, 1.5, f"Source panorama ({1.5:g}{TIMES})",
    )  # fmt: skip
    save_jpg(DOCS / "eyrieux-alignment.jpg", fig, width=1600, q=86)

    # exposure compensation off vs. on, across the whole ring (banding is a low-frequency error)
    n_img, n_ref, n_frame = eyr.variant("compare/no_exposure_comp", "eyrieux_noexp")
    fig = exposure_figure(
        eyr, n_img, n_ref, n_frame, pano, ref, fulls["eyrieux"][2],
        (f"No exposure compensation ({v['no_exposure_comp']['psnr_db']:.1f} dB)",
         f"Full pipeline ({v['full']['psnr_db']:.1f} dB)"),
    )  # fmt: skip
    save_jpg(DOCS / "eyrieux-exposure.jpg", fig, q=86)

    # (no seams figure: on a single-centre derived set nearest-centre and graph-cut seams score the
    # same, because there is no parallax or motion for a seam to hide; see docs/derived-sets.md)
    lac = scenes["lac-grand-desert"]
    l_pano, l_ref, _ = fulls["lac-grand-desert"]
    lv = lac.res["variants"]

    # simulated low-altitude drift (flat-ground approximation): rotation-only vs. drift model
    r_img, r_ref, _ = eyr.variant("parallax/rotation_only", "eyrieux_px_rotation", "parallax/photos")
    f_img, f_ref, _ = eyr.variant("parallax/full", "eyrieux_px_full", "parallax/photos")
    y0, x0 = pick_window(abs_err(r_img, r_ref), valid, 300, 170, (-70, -10))
    pv = eyr.res["parallax_test"]["variants"]
    fig = crop_figure(
        f_ref,
        [
            (r_img, r_ref, f"Rotation only ({pv['rotation_only']['psnr_db']:.1f} dB)"),
            (f_img, f_ref, f"Drift model ({pv['full']['psnr_db']:.1f} dB)"),
        ],
        y0, x0, 300, 170, 1.75, f"Source panorama (1.75{TIMES})",
    )  # fmt: skip
    save_jpg(DOCS / "eyrieux-parallax.jpg", fig, width=1600, q=86)

    # where matching runs short: the lake frame and a sky-heavy frame
    lake, lt = inlier_dots(lac, 12, 11, 13, "Lac Grand Desert, -25° row, lake frame")
    sky, st = inlier_dots(eyr, 4, 3, 5, "Eyrieux, +10° row, sky frame")
    fig = label_panels([lake, sky], [lt, st], gap=16, border=True, size=28)
    save_jpg(DOCS / "real-limits.jpg", fig, width=1600, q=86)

    # the zenith: photographed vs. filled
    save_jpg(DOCS / "eyrieux-zenith.jpg", zenith_figure(eyr, pano, fulls["eyrieux"][2]), q=86)

    # a real bug this data found: rays past the barrel-distortion fold landed inside the frame
    b_img, b_ref, b_psnr = before_fold_fix(lac)
    y0, x0 = pick_window(
        abs_err(b_img, b_ref) - abs_err(l_pano, l_ref), np.ones(l_pano.shape[:2], bool), 600, 300, (-40, 20)
    )
    fig = crop_figure(
        l_ref,
        [
            (b_img, b_ref, f"Before the fix ({b_psnr:.1f} dB)"),
            (l_pano, l_ref, f"After the fix ({lv['full']['psnr_db']:.1f} dB)"),
        ],
        y0, x0, 600, 300, 0.9, "Source panorama",
    )  # fmt: skip
    save_jpg(DOCS / "lac-grand-desert-fold.jpg", fig, width=1600, q=86)

    # OpenCV's stock stitcher on the same frames
    cvst = cv2.imread(str(eyr.out / "compare" / "opencv" / "eyrieux_opencv_stitcher.jpg"))
    if cvst is not None:
        save_jpg(DOCS / "eyrieux-opencv.jpg", opencv_figure(cvst, pano), q=86)


if __name__ == "__main__":
    main()
