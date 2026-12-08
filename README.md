# sphere-pano-stitcher

[![CI](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml/badge.svg)](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Turns the 20-30 photos of a drone sphere panorama into one 360° equirectangular JPEG, a
little-planet render and a WebGL viewer, using classical computer vision I wrote from scratch:
RootSIFT matching, bundle adjustment that also solves for the drone's drift, graph-cut seams and
multi-band blending. Below, it runs on real CC0 drone photography.

<img src="docs/eyrieux-viewer.webp" width="800" alt="The WebGL viewer on this pipeline's stitch of a derived set cut from a CC0 drone sphere of the Eyrieux valley (Daanvr, Wikimedia Commons): looking around, swooping into the little planet and back">

*The bundled viewer on this pipeline's stitch of the Eyrieux valley. Input: a 25-frame set cut
from a CC0 drone sphere by Daanvr on Wikimedia Commons ([SOURCES.md](SOURCES.md)), not a raw drone
capture (see below). [Phone width](docs/eyrieux-phone.jpg).*

[Real results](#results-on-real-photography) · [Quickstart](#quickstart) ·
[How it works](#how-it-works) · [Where it breaks](#where-this-breaks) ·
[Limitations](#other-limitations) · [Adapt it](docs/adapt.md) ·
[Want this for your team?](#want-this-for-your-team)

## Why I built this

The quick stitchers I tried treat a drone sphere as a camera spinning in place. A drone isn't one:
the gimbal angles are off by a few degrees, every frame has its own exposure, and the drone drifts
between shots. Each leaves a known artefact (misregistered ground, brightness bands, a wrap-around
line, a smeared zenith), so I built a pipeline that fixes them one at a time and measures each fix.

## Results on real photography

I couldn't find a public-domain set of *raw* drone sphere frames. What exists are CC0 drone
spheres that a DJI Mini 3 Pro already stitched. So `sphere-pano real` **cuts a drone-style shot set
out of each stitched panorama**, stitches it with this pipeline and scores the result against the
panorama it came from. The frames are real photography, **cut from a stitched panorama, not a raw
drone capture**. Each set has 25 frames in DJI-style rings with these disturbances added, seeded:

* gimbal error of 1° per axis and 2.5° of yaw (2.61° median in total);
* ±0.5 stop per-shot exposure, ±1.5 % white balance, noise, clipping, JPEG q92;
* a Mini 3 Pro-like lens: 24 mm equivalent, 4:3, barrel distortion, 0.3 stop vignetting.

<img src="docs/real-planets.jpg" width="800" alt="Little-planet renders of the three stitched derived sets: Eyrieux valley, Vallée de la Crotte under cumulus, and Lac Grand Desert with its glacial lake">

*Little planets of the three stitches; each set was cut from the named CC0 sphere by Daanvr.
Full panoramas: [Eyrieux](docs/eyrieux-360.jpg), [Crotte](docs/crotte-360.jpg),
[Lac Grand Desert](docs/lac-grand-desert-360.jpg).*

PSNR and SSIM are measured only where a frame saw the scene, excluding the top 15° and bottom 20°
that DJI's stitcher filled. Orientation error is against the true cut poses.

| Scene | Gimbal angles only | Bundle adjusted | PSNR / SSIM (full pipeline) | No exposure compensation |
|---|---|---|---|---|
| Eyrieux (valley, village) | 2.61°, 19.6 dB | **0.014°** | **33.1 dB / 0.953** | 25.9 dB |
| Vallée de la Crotte (forest, cumulus) | 2.61°, 17.2 dB | **0.015°** | **27.0 dB / 0.936** | 24.1 dB |
| Lac Grand Desert (lake, scree) | 2.61°, 16.3 dB | **0.014°** | **29.7 dB / 0.943** | 24.8 dB |

From [`docs/real-results.json`](docs/real-results.json), written by the `real` command in the
quickstart (Apple M4 Max, about 14 minutes for all three scenes). **These scores are an upper
bound**: the reference contains DJI's own seams, and the cut frames share one centre and one
instant, so there is no parallax or motion. On these sets, nearest-centre seams score the same as
graph cut, rotation-only bundle adjustment the same as the drift model, and a feather blend
slightly higher than multi-band (33.7 / 27.5 / 30.6 dB). Those stages earn their place on the
[synthetic scene](docs/synthetic-results.md), where things move and the drone drifts. OpenCV's
`cv2.Stitcher` on the same frames leaves 17-20 % of its mosaic empty, with no wrap or zenith
([figure](docs/eyrieux-opencv.jpg)).

**Bundle adjustment** on a matched crop, against the source (mean error 38.5 vs. 4.3 levels):

<img src="docs/eyrieux-alignment.jpg" width="800" alt="Eyrieux derived set: matched crops of the source, the gimbal-only stitch and the bundle-adjusted stitch, with error maps against the source">

**Exposure banding**, fixed. Without compensation, 90 % of pixels are within 0.43 stops of the
source, in photo-shaped tiles; with it, within 0.03 stops:

<img src="docs/eyrieux-exposure.jpg" width="800" alt="Eyrieux derived set: the stitch without exposure compensation, its brightness error against the source in stops showing photo-shaped bands, and the full pipeline's near-zero error">

**A bug the real data found.** Barrel distortion folds back about 74° off-axis, and the lens model
still returned pixels past that point, pasting sky into the Lac Grand Desert scree. Fixed in
`geometry.distortion_ok`, with a test; that scene went from 28.0 to 29.7 dB
([before/after](docs/lac-grand-desert-fold.jpg)).

Inliers between two real frames, 87 % under 1 px: [figure](docs/real-matches.jpg). All 75
orientations: [chart](docs/real-orientation.svg). Generator, scoring and tolerances:
[docs/derived-sets.md](docs/derived-sets.md).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/); dependencies are pinned in `uv.lock`.

```bash
gh repo clone nireson/sphere-pano-stitcher && cd sphere-pano-stitcher && uv sync
uv run sphere-pano fetch          # 3 CC0 spheres, 27 MB, SHA-1/SHA-256 checked
uv run sphere-pano real --compare --parallax-test --results docs/real-results.json
uv run sphere-pano view docs/eyrieux-360.jpg
uv run sphere-pano demo           # synthetic shoot with known ground truth, about 25 s
```

Add `--check docs/real-results.json` to compare a fresh run with the committed numbers within
the stored tolerance. CI runs the real path on one scene at half resolution, plus ruff, 87
tests and the demo. For your own photos: `uv run sphere-pano stitch /path/to/DCIM`
([guide](docs/your-own-photos.md)).

## How it works

```mermaid
flowchart LR
    A[JPEGs + gimbal XMP] --> C[RootSIFT + guided matching<br/>MAGSAC++]
    C --> E[Bundle adjustment<br/>rotation + drift]
    E --> F[Exposure, white balance,<br/>vignetting]
    F --> S[Graph-cut seams]
    S --> H[Multi-band blend]
    H --> I[Zenith fill]
    I --> K[GPano JPEG,<br/>little planet, viewer]
```

1. **Matching.** RootSIFT, exact nearest neighbours, a ratio test, a guided filter from the gimbal
   prior and a MAGSAC++ homography check.
2. **Bundle adjustment.** My own Levenberg-Marquardt solver on SO(3) with analytic Jacobians and a
   Cauchy loss. It solves rotations, focal length and two distortion terms and, when it lowers the
   error, each camera centre plus a ground plane.
3. **Photometry.** Per-photo exposure, white balance and a shared vignetting curve, in linear light.
4. **Seams and blending.** Alpha-expansion graph cuts and Laplacian pyramids on a canvas that
   wraps at ±180°.
5. **Zenith fill and output.** A membrane fill with a sky prior, then GPano XMP written into the
   JPEG. The viewer is one dependency-free WebGL 2 file.

The cost function, references and synthetic figures are in [docs/algorithm.md](docs/algorithm.md);
performance, code layout and tests in [docs/engineering.md](docs/engineering.md).

## Where this breaks

* **Texture-free sky.** The +10° ring of Eyrieux is 60 % texture-free and gets a median 2,937
  matches per frame against 4,779-5,759 for the ground rings. It still aligns to 0.012°, but
  only through the strip of land in each frame ([figure](docs/real-limits.jpg)).
* **Water.** No inliers land on Lac Grand Desert's lake; the frame over it keeps 3,022 matches
  against a ring median of 4,585, all from the shore ([figure](docs/real-limits.jpg)).
* **The zenith.** Frames reach about +37°; the sky above is filled, not photographed
  ([figure](docs/eyrieux-zenith.jpg)).
* **Low-altitude parallax.** With 0.6 m of simulated drift at 15 m, a rotation-only solve
  misses by 0.724° (22.4 dB); the drift model gets 0.016° (32.9 dB)
  ([figure](docs/eyrieux-parallax.jpg)). The drift is a **flat-ground approximation** cut from one
  panorama, which flatters a model that assumes flat ground. Tall objects near the drone can
  still double.
* **Moving objects.** A single panorama can't show them. On the synthetic scene with moving
  clouds, graph-cut seams ghost 2.4 % of the sky against 3.7 % for nearest-centre seams.

## Other limitations

* Gimbal yaw and pitch in XMP are required. Other brands' photos are rejected at scan time;
  there is no features-only fallback yet ([what to do](docs/adapt.md)).
* Built for spheres shot from one spot, not general structure from motion.
* All photos in a set must be the same size.
* Native 12 MP output needs roughly 18 GB of RAM; the width is capped on smaller machines.

## Want this for your team?

I'm Nelson Ireson. I can adapt it to another drone brand's metadata, brand the viewer
for embedding on your site, or set up batch processing of a card full of flights for a survey or
real-estate team. [docs/adapt.md](docs/adapt.md) covers the metadata a team's cards need, privacy
defaults and a ready-to-copy embed snippet. My consultancy,
[Tidemill](https://tidemillworks.com), takes on this kind of work, and you can also hire me on [Upwork](https://www.upwork.com/freelancers/~013b6b47ed435118a5). I'm on GitHub as
[@nireson](https://github.com/nireson).

## License

Code: MIT, copyright 2026 Nelson Ireson ([LICENSE](LICENSE)). Source panoramas: CC0 1.0, by Daanvr
on Wikimedia Commons, listed with hashes in [SOURCES.md](SOURCES.md). Neither Wikimedia, the
creator nor DJI is involved with or endorses this project.
