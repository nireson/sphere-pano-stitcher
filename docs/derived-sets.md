# Synthetic benchmark with ground truth: shot sets cut from CC0 panoramas

The headline result in the [README](../README.md) is a real 33-frame capture from my own drone. A
real capture has no ground truth, though, so accuracy is measured here instead: the tool **cuts a
drone-style shot set out of an already-stitched panorama**, stitches it with this pipeline, and
scores the result against the panorama it came from. The sources are three CC0 drone spheres that
a DJI Mini 3 Pro stitched on board (listed in [SOURCES.md](../SOURCES.md)).

The frames are real photography. They are **not a raw drone capture**, and the sections below say
exactly what that changes. Seeded disturbances: gimbal error of 1° per axis and 2.5° of yaw (2.61°
median), ±0.5 stop exposure, white balance, noise, and a Mini 3 Pro-like lens with barrel
distortion and vignetting.

## Summary

<img src="real-planets.jpg" width="800" alt="Little-planet renders of the three stitched derived sets: Eyrieux valley, Vallée de la Crotte under cumulus, and Lac Grand Desert with its glacial lake">

*Little planets of the three stitches (CC0 spheres by Daanvr). Full panoramas:
[Eyrieux](eyrieux-360.jpg), [Crotte](crotte-360.jpg), [Lac Grand Desert](lac-grand-desert-360.jpg).
[Viewer recording](eyrieux-viewer.webp).*

| Scene | Gimbal angles only | Bundle adjusted | PSNR / SSIM (full pipeline) | No exposure compensation |
|---|---|---|---|---|
| Eyrieux (valley, village) | 2.61°, 19.7 dB | **0.014°** | **35.1 dB / 0.953** | 26.8 dB |
| Vallée de la Crotte (forest, cumulus) | 2.61°, 17.5 dB | **0.015°** | **31.0 dB / 0.939** | 26.5 dB |
| Lac Grand Desert (lake, scree) | 2.61°, 16.4 dB | **0.014°** | **31.0 dB / 0.944** | 25.5 dB |

Orientation error is against the true cut poses; PSNR and SSIM are measured only where a frame saw
the scene (not the top 15° or bottom 20° that DJI's stitcher filled). Numbers are from
[`real-results.json`](real-results.json). PSNR rose by 1.2-4.0 dB on all three scenes with the
zenith-fill change of 2026-12-13 (the fill's feather reaches into the scored area and now follows
the photos' brightness there); orientations did not change. **These scores are an upper bound**: the reference
contains DJI's own seams, and the cut frames share one centre and one instant, so there is no
parallax or motion. On these sets graph-cut seams, the drift model and multi-band blending score no
better than their simpler alternatives; they earn their place on the
[synthetic scene](synthetic-results.md), where things move and the drone drifts.

On the derived sets, texture-free sky and water behave as on the real capture: the +10° ring of
Eyrieux is 60 % texture-free and gets a median 2,937 matches per frame against 4,779-5,759 for the
ground rings, yet aligns to 0.012° through the strip of land in each frame; no inliers land on Lac
Grand Desert's lake ([figure](real-limits.jpg)). With 0.6 m of simulated drift at 15 m, a
rotation-only solve misses by 0.724° (22.5 dB) and the drift model gets 0.016° (34.7 dB)
([figure](eyrieux-parallax.jpg)); that drift is a flat-ground approximation, which flatters a model
that assumes flat ground.

## Commands

```bash
uv run sphere-pano fetch                       # 27 MB from Wikimedia Commons, SHA-1/SHA-256 checked
uv run sphere-pano real --compare --parallax-test --results docs/real-results.json
uv run sphere-pano real --compare --parallax-test --check docs/real-results.json -o recheck  # re-run, compare
uv run sphere-pano derive any-equirect.jpg my-set       # cut a set from any 2:1 panorama
```

`real` writes everything under `real-output/<scene>/`: the derived frames and `truth.json`, the
stitch, little planet, seam overlay, the source resampled into the stitch's frame (for
side-by-side crops), every ablation variant and OpenCV's result. The numbers go to the results
JSON. `--check` compares a fresh run with a committed results file and exits 1 if any number is
outside the tolerance stored in that file (0.02° for angles, 0.3 dB for PSNR, 0.005 for SSIM and
5 % for counts). Timings are not compared.

`--check` needs the same flags as the run that wrote the file. The committed file was written on
an Apple M4 Max (16 CPUs, 128 GB RAM; recorded in the JSON) in about 14 minutes for all three
scenes, with other jobs running. A second run of the Eyrieux main stitch on the same machine
gave identical numbers. The CI job runs one scene at half resolution
(`--source-width 4096 --photo-width 672 --width 2048`), which took 16 s of stitching locally, after
fetching the 7.5 MB source once and caching it.

## Figures and the viewer recording

```bash
scripts/make_real_demo.sh                    # fetch, cut, stitch, score, figures, viewer (~15 min)
SKIP_STITCH=1 scripts/make_real_demo.sh      # figures and viewer only, from an existing real-output/
```

`scripts/make_real_figures.py` reads `real-output/` and `docs/real-results.json` and writes the
real-material images in `docs/` (listed in its docstring and in [SOURCES.md](../SOURCES.md)).
Every error map compares a stitch with the source rendered in *that stitch's own* solved frame,
through the same tone curve, so a global rotation is not counted as error. Crop windows are
picked automatically as the place where the weaker variant does worst, which shows each
comparison at its most telling spot rather than a typical one; the whole-panorama numbers in
the titles are the fair summary. `scripts/make_demo.py docs/eyrieux-360.jpg --prefix eyrieux
--phone` records the viewer (desktop animation, a still and a 390 px phone screenshot) and fails
if the page logs a console error.

## What a derived set contains

`src/spherepano/derive.py`, seeded (default seed 7): the same source, seed and settings give
byte-identical frames (a test checks this).

| Property | Value | Why |
|---|---|---|
| Pattern | 25 frames: rings of 8 at gimbal pitch +10°, -25° and -60°, plus one at -90° | DJI's Sphere mode shoots rings like these plus a nadir frame. DJI does not publish its exact angles; these give about 25 % overlap with this lens. |
| Lens | 24 mm equivalent on a 4:3 sensor (82° diagonal), f/1.7, 6.7 mm, k1 = -0.012 barrel distortion, about 0.3 stop corner vignetting | DJI Mini 3 Pro-like (camera FC3582, the camera that shot the sources). |
| Frame size | 1344 x 1008 by default (the 4032 x 3024 sensor / 3) | At 8192 px the source holds about 23 px per degree. A 1344 px frame has about 19, so no frame claims detail the source does not have. |
| Gimbal error | XMP angles differ from the true pose by 1° (1 sigma) per axis in the camera frame and 2.5° of compass yaw. That is a median of about 2.6° in total. | The size of error the bundle adjustment has to remove on a real flight. |
| Exposure | ±0.5 stop per frame, centred on the median, written to EXIF as the shutter time | Auto exposure. The pipeline reads it as a prior and then estimates the gains from the overlaps. |
| Other | ±1.5 % white balance per channel, clipped highlights, sensor noise (1.2 levels), JPEG q92 | So the photometric model has realistic work to do. |
| Metadata | DJI `drone-dji` gimbal XMP, relative altitude, EXIF exposure, ISO, f-number and focal length. No GPS. Each frame's XMP and EXIF description says it was cut from a stitched panorama. | The parser reads the frames as it would a DJI card. The true poses go to `truth.json`, not into the frames. |
| Drift | Off by default. `--drift`/`--parallax-test` move the camera between shots using a **flat-ground approximation**. | See below. |

## What the scores mean

- **Reference.** The source panorama is resampled into the stitch's frame, after removing the
  single global rotation between solution and truth (a gauge freedom). It then goes through the
  same tone curve as the stitch. PSNR and SSIM (Wang et al. 2004, 11 px Gaussian window on luma)
  are computed only where a derived frame actually saw the scene, and never in the top 15° or the
  bottom 20°, which DJI's stitcher filled in. The edge of that region is eroded by 5 px.
- **Orientation error** is the angle between each solved rotation and the true cut pose, after the
  same global rotation is removed. "Gimbal" is the same measure for the raw XMP angles.
- **Upper bound.** The source has DJI's own seams in it. The cut frames share one centre of
  projection (no parallax) and were all taken at one instant (nothing moves between them). A
  real capture of the same scene would score lower, so read these numbers as the best this
  pipeline can do on this imagery, not as absolute accuracy.
- **Per-frame diagnostics** in the results JSON: matches kept after pruning, orientation error,
  the share of each frame above the horizon, and the share with almost no texture (local standard
  deviation under 2 grey levels after a light blur). Summaries per ring show where the matcher
  runs short, for example the upward ring over clear sky or the frames over the lake.

## Flat-ground drift (the parallax test)

One panorama has a single centre of projection and no depth map, so it cannot reproduce real
parallax. `--parallax-test` approximates it. The camera drifts up to 0.6 m between shots at 15 m
above the ground. Rays below the horizon are intersected with a flat plane 15 m down, and rays above
it are left at infinity. Hills are treated as flat. The pipeline's drift model assumes the same
flat ground, so this test flatters it. The quantitative evidence for the drift model stays on
the synthetic scene, where the ground truth is exact (see [synthetic-results.md](synthetic-results.md)).

## A bug the real data found

The first full run scored Lac Grand Desert at 28.0 dB, and nearest-centre seams there at
26.7 dB, well below graph cut. The crops showed why: a ridge and a patch of sky pasted into the
scree below the horizon. With barrel distortion (k1 < 0) the lens polynomial turns over about 74°
off-axis. Rays beyond that have no image, but the Newton solve in `distort_norm` still returned a
pixel, sometimes inside the frame, so the warp painted content from the wrong direction.
`geometry.cam_to_pixel` now keeps only solutions on the rising branch that reproduce the ray
(`distortion_ok`, with a test). After the fix Lac Grand Desert scored 29.7 dB, and the other two
scenes did not change. The synthetic scene has no lens distortion, so its numbers are untouched.
[A matched crop before and after](lac-grand-desert-fold.jpg).

A consequence for the ablations: on a derived set, nearest-centre and graph-cut seams now score
the same on all three scenes. The frames share one centre of projection and one instant, so a
seam has no parallax or motion to hide. The evidence that graph-cut seams matter stays on the
synthetic moving-cloud test.

## Reproducibility notes

- SIFT, exact nearest-neighbour matching and seeded MAGSAC++ are deterministic on one machine.
  Across machines and OpenCV builds, expect the small differences that `--check` tolerates.
- Memory: the 8192 px source is decoded once per scene (100 MB as 8-bit pixels). Peak memory of the
  stitch itself was not measured for this run.

## More results on the real sets

**Bundle adjustment** on a matched crop, against the source (mean error 38.5 vs. 4.3 levels):

<img src="eyrieux-alignment.jpg" width="800" alt="Eyrieux derived set: matched crops of the source, the gimbal-only stitch and the bundle-adjusted stitch, with error maps against the source">

**Exposure banding**, fixed. Without compensation, 90 % of pixels are within 0.43 stops of the
source, in photo-shaped tiles; with it, within 0.03 stops:

<img src="eyrieux-exposure.jpg" width="800" alt="Eyrieux derived set: the stitch without exposure compensation, its brightness error against the source in stops showing photo-shaped bands, and the full pipeline's near-zero error">

Inliers between two real frames, 87 % under 1 px: [figure](real-matches.jpg). All 75 orientations
(gimbal error is measured the same way as the solved error, up to one global rotation, so its median
is 2.61° in every scene): [chart](real-orientation.svg).
