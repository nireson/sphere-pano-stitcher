# sphere-pano-stitcher

[![CI](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml/badge.svg)](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Turns the 20-30 photos of a drone sphere panorama into one 360° equirectangular JPEG (tagged so
Facebook, Google Photos and other 360 viewers treat it as a photo sphere) plus a little-planet
render. Under the hood: RootSIFT matching, a bundle adjuster I wrote from scratch that also solves
for the drone's drift between shots, graph-cut seams, multi-band blending and a WebGL viewer. It is
classical computer vision throughout, with no ML models.

![The WebGL viewer: looking around a stitched synthetic panorama, then swooping into the little-planet view and back](docs/demo.gif)

*The bundled viewer showing a stitched panorama. Regenerate with `scripts/make_demo.sh`.*

## Results on a synthetic shoot with known ground truth

Every image on this page is synthetic. Real drone photos carry GPS coordinates, so none are
committed here. Instead, `sphere-pano demo` renders a 23-photo sphere shoot of a procedural scene
(fields, a road grid, buildings, clouds) through the same pattern a DJI drone flies. Each frame
gets realistic gimbal noise (about 2° of error), its own auto exposure (±0.6 stops) and **camera
drift**: the virtual drone wanders up to 0.4 m between shots, 50 m above flat ground. The demo then
stitches the photos and scores the result against the scene rendered directly.

| | Orientation error (median) | PSNR, ground | PSNR, everything photographed |
|---|---|---|---|
| Gimbal angles only, no bundle adjustment | 2.12° | 20.3 dB | 21.1 dB |
| Bundle adjustment, rotation-only camera model | 0.116° | 32.0 dB | 32.5 dB |
| **Full pipeline (rotation + drift model)** | **0.028°** | **34.9 dB** | **34.6 dB** |

From [`docs/results.json`](docs/results.json), written by `scripts/make_figures.py`. The
reprojection error of the full solve is 0.58 px median. The drift model is chosen automatically
because it lowers that error, and it recovers the positions of the 15 ground-facing photos to a
few centimetres. FLANN's randomised k-d trees make each run's match set a little different, so
the numbers move by a few thousandths of a degree and up to about 1 dB between runs and platforms. Run `uv run sphere-pano demo --compare` to reproduce the table.

| Stitched output | Ground truth (same frame, same tone curve) |
|---|---|
| ![Stitched equirectangular panorama of the synthetic scene](docs/synthetic-equirect.jpg) | ![The synthetic scene rendered directly](docs/synthetic-ground-truth.jpg) |

No photo covers the sky more than about 45° above the horizon, as on a real drone shoot, so the
smooth dome at the top of the stitched image is filled in, not recovered. That region is left out
of the scores.

What drift does to the ground, and what modelling it fixes (zoomed 3x; the error maps are the
absolute difference from the truth, amplified 6x):

![Ground truth, rotation-only stitch and drift-model stitch of the same patch of road, with error maps](docs/drift-crop.jpg)

## Why I built this

I shoot sphere panoramas with a drone. Most quick stitchers treat a shoot like that as a camera
spinning in place and feather every photo into its neighbours. On drone sets that leaves doubled
trees and broken roads on the ground, brightness bands between frames, a line where the image wraps
around, and a smeared patch over the zenith. Each of those has a known cause and a known fix in the
computer-vision literature, so I wrote a pipeline that deals with them one at a time. The most
unusual part is that it models the drone's drift in the wind between shots instead of assuming it
holds still. That drift is a major source of doubling on the ground, as the figure above shows.

It works with DJI sphere panoramas (it reads the `drone-dji` XMP metadata DJI writes into every
frame) and with any photo set that carries the same gimbal yaw/pitch/roll tags.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Python 3.11+ (3.12 by default via `.python-version`) and
all dependencies are pinned in `uv.lock` and installed automatically.

```bash
gh repo clone nireson/sphere-pano-stitcher && cd sphere-pano-stitcher
uv sync

uv run pytest                     # unit + end-to-end tests (about 20-30 s)
uv run sphere-pano demo           # synthetic shoot -> stitch -> accuracy report (about 20 s)
uv run sphere-pano demo --compare # also stitch without bundle adjustment and without the drift model
uv run sphere-pano view demo-output/stitched/synthetic_360_2048x1024.jpg   # WebGL 360 viewer
```

The demo ends with a report like this:

```
Results (full pipeline)
  reprojection error      median 0.58 px, rms 0.91 px over 3479 matches
  orientation error       median 0.033 deg, max 0.066 deg (gimbal angles: 2.12 deg, 64x better)
  drift model             chosen; positions of the 15 ground-facing photos within 6 cm rms (true drift 31 cm rms)
  PSNR vs. ground truth   33.9 dB photographed area, 33.8 dB ground
```

`--drift 0` gives a drone that hovers perfectly. The drift model is then not chosen, and the
orientation error is about 0.04°.

Your own photos: `uv run sphere-pano stitch /path/to/DCIM --out output`. See
[docs/your-own-photos.md](docs/your-own-photos.md) for options, privacy notes and troubleshooting.

## How it works

```mermaid
flowchart LR
    A[JPEGs + gimbal XMP] --> B[Group into sets<br/>time, GPS, altitude, directions]
    B --> C[RootSIFT features]
    C --> D[Guided matching<br/>ratio test + MAGSAC++]
    D --> E[Bundle adjustment<br/>robust Levenberg-Marquardt]
    E --> F[Exposure, white balance,<br/>vignetting in linear light]
    F --> G[Graph-cut seams<br/>alpha expansion on the sphere]
    G --> H[Multi-band blend<br/>periodic, log radiance]
    H --> I[Zenith fill<br/>harmonic, polar projection]
    I --> J[Tone map + dither]
    J --> K[GPano-tagged JPEG<br/>+ little planet]
```

**1. Metadata and grouping.** Every frame's gimbal yaw/pitch/roll gives a starting orientation
good to a few degrees. Mixed folders are split into panorama sets by capture time, GPS distance,
altitude and repeated directions. Duplicate frames (the same set copied twice) are dropped.

**2. Features and matching** ([`features.py`](src/spherepano/features.py)). SIFT on a
contrast-equalised image, converted to RootSIFT. Only pairs whose prior orientations overlap are
matched. A match must pass Lowe's ratio test, land near where the gimbal prior predicts, and agree
on a homography under MAGSAC++.

![Inlier matches between two neighbouring frames](docs/matches.jpg)

**3. Bundle adjustment** ([`bundle.py`](src/spherepano/bundle.py), [`align.py`](src/spherepano/align.py)).
A Levenberg-Marquardt solver written from scratch on NumPy, with analytic Jacobians (checked
against finite differences in the tests). The unknowns are a rotation per photo, parameterised on
SO(3) as $R_k = \exp([\omega_k]_\times)\,R_k^{0}$ around the gimbal reading, a shared focal length,
two radial distortion terms and, optionally, each photo's camera centre $c_k$ plus the distance
$H$ to a ground plane. It minimises

$$
E = \sum_{\text{matches}} \rho\big(\lVert f_0\,(\hat u_{ab} - d_b)\rVert^2\big)
  + \sum_k \lVert \omega_k \rVert^2_{\Sigma_\omega}
  + \sum_k \lVert c_k - \bar c_k \rVert^2_{\Sigma_c},
\qquad \rho(s) = \sigma^2 \log\!\left(1 + s/\sigma^2\right)
$$

where $d_b$ is the measured ray of the match in photo $b$, and $\hat u_{ab}$ is the ray from photo
$a$ intersected with the scene model and seen again from $b$'s centre. The scene model puts the
ground on the plane and the sky at infinity. The Cauchy loss $\rho$ is handled with IRLS weights.
The priors keep rotations near the gimbal (tighter in tilt than in yaw) and centres near the
GPS/barometer track. A drone hovering in wind drifts 0.2-0.6 m between shots. That shows up as
parallax on the ground, which rotations alone cannot explain. The solve runs in three stages:
rotation only, then rotation vs. drift model chosen by error, then prune outliers and polish. At
the end it re-levels the horizon against the average gimbal tilt. Sky matches between frames taken
more than a few seconds apart are dropped first, because clouds move.

![Orientation error per photo: gimbal angles around 0.5-5 degrees, solved orientations around 0.01-0.06 degrees](docs/orientation-error.svg)

**4. Photometric model** ([`photometric.py`](src/spherepano/photometric.py)). Drones auto-expose
every frame, sometimes stops apart. A robust linear least-squares fit over the overlaps solves
per-photo exposure, per-channel white balance and a shared radial vignetting curve in linear light,
with the EXIF exposure as a prior.

**5. Seams** ([`seams.py`](src/spherepano/seams.py)). Alpha-expansion graph cuts (PyMaxflow) on a
periodic equirect grid. The data term prefers photo centres and avoids blown highlights and crushed
shadows. The smoothness term is the colour disagreement across the cut, weighted by the true edge
length on the sphere. The seams end up where the photos agree. `--debug` writes this overlay, one
tint per source photo:

![Graph-cut seams: each photo's region tinted a different colour, seams in white](docs/seams.jpg)

**6. Blending** ([`blend.py`](src/spherepano/blend.py)). Laplacian-pyramid blending in log
radiance on a canvas that wraps at ±180°, so there is no line where the image's left and right
edges meet.

**7. Hole fill** ([`fill.py`](src/spherepano/fill.py)). The sky above the top row is reprojected
into a pole-centred image and filled with a coarse-to-fine harmonic (membrane) interpolation of the
low-passed surrounding sky. The fill starts a little inside the coverage edge, where the outermost
pixels are least reliable, and is feathered back in over a few degrees.

**8. Output** ([`output.py`](src/spherepano/output.py)). Edge-aware sky/ground tone balance, a soft
highlight shoulder and dithered 8-bit quantisation. GPano XMP and EXIF are then written straight
into the JPEG segments. (The demo turns the tone balance and auto exposure off, so its output can
be compared with the truth pixel for pixel.)

**The viewer** ([`viewer/index.html`](src/spherepano/viewer/index.html)) is one static HTML file
using plain WebGL 2. A single fragment shader casts a ray per pixel. Its projection blends
continuously from rectilinear to stereographic, as a general perspective projection with the eye
sliding back from the sphere's centre to its surface, so the little-planet swoop is one animated
parameter. The local server exposes only the requested panorama, never the folder around it.

![The viewer's interface](docs/viewer.jpg)

## Where this is useful

* **Property and venue tours.** A stitched sphere from 50-100 m up shows a site and its
  surroundings in one link. The output is a standard GPano JPEG that works with existing 360 hosts,
  or with the bundled viewer on any static host.
* **Construction and land progress.** The same flight pattern repeated over months gives
  comparable spheres. Accurate alignment matters there because people compare details between
  dates.
* **Batch processing a card full of flights.** `scan` finds every set on an SD card by itself, and
  `stitch` runs them all.

Adapting it for other drones mostly means reading their gimbal metadata in
[`metadata.py`](src/spherepano/metadata.py). Everything downstream only needs a rough orientation
per photo.

## Architecture and stack

Python 3.11+, NumPy, OpenCV (SIFT, FLANN, MAGSAC++, remapping, pyramids), PyMaxflow (graph cuts),
Pillow (EXIF). The viewer has no dependencies.

```
src/spherepano/
  metadata.py     XMP/EXIF parsing, set grouping, duplicate detection, sphere coverage
  geometry.py     SO(3) exp/log/left Jacobian, camera model, equirect coordinates
  features.py     RootSIFT, candidate pairs, guided matching + MAGSAC++
  bundle.py       bundle-adjustment problem and Levenberg-Marquardt solver
  align.py        staged alignment, drift prior, horizon levelling
  projection.py   photo pixel <-> panorama direction, footprints
  photometric.py  exposure/white-balance/vignetting solve, tone mapping
  warp.py         resampling a photo onto the wrapping equirect canvas
  seams.py        alpha-expansion graph-cut seams
  blend.py        periodic multi-band blending
  fill.py         zenith/nadir hole fill
  output.py       GPano XMP + EXIF JPEG writer, little planet
  pipeline.py     end-to-end stitch()
  synthetic.py    ground-truth scene (sky at infinity, ground plane) + drifting-drone shoot
  evaluate.py     scoring a stitch against the scene: PSNR, orientation and drift error
  viewer/         WebGL 2 viewer (index.html) and a tiny localhost server
  cli.py          sphere-pano scan | stitch | demo | view
scripts/
  make_demo.sh    regenerate everything in docs/ (figures, results.json, viewer still, demo.gif)
  make_figures.py figures + results.json from a demo run
  make_demo.py    records the viewer GIF frame by frame in headless Chrome (Playwright + ffmpeg)
tests/            geometry, BA convergence + Jacobian checks, round trip, end to end, drift, CLI, viewer
```

## Tests

`uv run pytest` covers:

* rotation and projection math (yaw/pitch/roll and SO(3) round trips, the left Jacobian, lens
  distortion inverse, pixel/direction and equirect round trips);
* the bundle adjuster on synthetic correspondences: convergence from noisy gimbal angles,
  robustness to 10 % outliers, analytic Jacobians against finite differences for both models, and
  recovery of camera drift from ground parallax;
* a round trip that renders views of a known scene, stitches them with the true camera model and
  checks the result against the scene rendered directly (PSNR > 30 dB), plus continuity across
  the ±180° edge;
* the full pipeline on a synthetic shoot written to disk with drone-style XMP: orientation error,
  recovered exposure differences, GPano tags, sky fill, and the CLI;
* a drifting-drone shoot: the drift model is chosen, the recovered camera positions match the true
  ones, and the ground scores better than with the rotation-only model;
* CLI argument checks (bad widths, out-of-range values, missing paths, duplicate photos);
* the viewer server (only the requested file is served, busy ports fall back to a free one) and a
  check that the viewer's CSS cannot keep a hidden overlay on screen.

CI runs ruff, the tests and the demo on Ubuntu and macOS.

## Limitations

* Built for sphere panoramas shot from one spot. It is not a general structure-from-motion tool
  and does not handle a moving camera or photos without gimbal metadata.
* Parallax is modelled for a flat ground plane only. Tall objects close to the drone can still
  double.
* The sky above the top row of photos is invented by the fill: a smooth gradient that continues
  the colours around it. That looks right for clear or evenly overcast skies and plainly smooth
  under broken cloud.
* The scores above come from a synthetic scene. It has drift, noise and exposure changes, but no
  moving water, lens flare, rolling shutter or trees in the wind.
* Native-resolution output of a 12 MP set is about 17,000 x 8,700 px and needs roughly 18 GB of
  RAM. The output width is capped automatically on machines with less memory.
* The viewer loads the whole image as one texture and downsizes anything wider than the GPU's
  texture limit (often 16,384 px). Use the `*_preview.jpg` for sharing on the web.

## License

MIT, copyright 2026 Nelson Ireson. See [LICENSE](LICENSE).
