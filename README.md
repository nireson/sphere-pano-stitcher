# sphere-pano-stitcher

[![CI](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml/badge.svg)](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Turns the 20-30 photos of a drone sphere panorama into one 360° equirectangular JPEG (tagged so
Facebook, Google Photos and other 360 viewers treat it as a photo sphere) plus a little-planet
render. Under the hood: RootSIFT matching, a bundle adjuster I wrote from scratch that also solves
for the drone's drift between shots, graph-cut seams, multi-band blending and a WebGL viewer. It is
classical computer vision throughout, with no ML models.

<img src="docs/demo.webp" width="800" alt="The WebGL viewer: looking around a stitched synthetic panorama, then swooping into the little-planet view and back">

*The bundled viewer showing a stitched synthetic panorama. Regenerate with `scripts/make_demo.sh`.*

## Results on a synthetic shoot with known ground truth

Every image on this page is synthetic. Real drone photos carry GPS coordinates, so none are
committed here. Instead, `sphere-pano demo` renders a 23-photo sphere shoot of a procedural scene
(fields, a road grid, buildings, clouds) through the same pattern a DJI drone flies. Each frame
gets realistic gimbal noise (about 2° of error), its own auto exposure (±0.6 stops) and **camera
drift**: the virtual drone wanders up to 0.4 m between shots, 50 m above flat ground. The demo then
stitches the photos and scores the result against the scene rendered directly.

| | Orientation error (median) | PSNR, ground | PSNR, all photographed pixels |
|---|---|---|---|
| Gimbal angles only, no bundle adjustment | 2.12° | 20.3 dB | 21.1 dB |
| Bundle adjustment, rotation-only camera model | 0.119° | 31.9 dB | 32.5 dB |
| **Full pipeline (rotation + drift model)** | **0.027°** | **34.0 dB** | **34.0 dB** |

From [`docs/results.json`](docs/results.json). Matching uses exact nearest neighbours and a seeded
MAGSAC++, so `uv run sphere-pano demo --compare` gives these same numbers on every run on my Mac.
Other platforms and OpenCV builds may differ in the last digit. This is the report block from the
run that made the figures:

```
Results (full pipeline)
  reprojection error      median 0.58 px, rms 0.92 px over 3480 matches
  orientation error       median 0.027 deg, max 0.061 deg (gimbal angles: 2.12 deg, 77x better)
  drift model             chosen; positions of the 15 ground-facing photos within 5 cm rms (true drift 31 cm rms)
  PSNR vs. ground truth   34.0 dB photographed area, 34.0 dB ground
```

The drift model is chosen automatically because it lowers the reprojection error, and it recovers
the positions of the 15 ground-facing photos to a few centimetres.

| Stitched output | Ground truth (same frame, same tone curve) |
|---|---|
| ![Stitched equirectangular panorama of the synthetic scene](docs/synthetic-equirect.jpg) | ![The synthetic scene rendered directly](docs/synthetic-ground-truth.jpg) |

No photo covers the sky more than about 45° above the horizon, as on a real drone shoot, so the
smooth dome at the top of the stitched image (above the last clouds) is filled in, not recovered.
That region is left out of the scores.

### Compared with OpenCV's stock stitcher

The free, obvious alternative is `cv2.Stitcher`. Here it is on the same 23 photos (PANORAMA mode,
its default spherical warper, graph-cut seams and multi-band blending, wave correction off because
it assumes a level horizontal sweep):

![OpenCV's cv2.Stitcher output, a bell-shaped warped mosaic with black corners, next to this pipeline's full equirectangular panorama](docs/opencv-baseline.jpg)

It finishes in about 4 s and produces a 2,762 × 1,382 mosaic that is 43 % empty, bent into an arch
around the nadir, with no wrap at ±180° and no zenith. That isn't a bug in OpenCV. Its stitcher is
built for horizontal sweeps and ignores the gimbal metadata, so it has no idea the photos form a
sphere. Nothing in it can be loaded into a 360 viewer, which is why there is no PSNR for it.

### What modelling drift fixes

Zoomed 3×, with error maps (absolute difference from the truth, amplified 6×):

![Ground truth, rotation-only stitch and drift-model stitch of the same patch of road, with error maps and a colour scale](docs/drift-crop.jpg)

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

uv run pytest                     # unit + end-to-end tests (about 25-40 s)
uv run sphere-pano demo           # synthetic shoot -> stitch -> accuracy report (about 20 s)
uv run sphere-pano demo --compare # also gimbal-only, rotation-only and OpenCV's stitcher (about 50 s)
uv run sphere-pano view demo-output/stitched/synthetic_360_2048x1024.jpg   # WebGL 360 viewer
```

`--drift 0` gives a drone that hovers perfectly. The drift model is then not chosen.

Your own photos: `uv run sphere-pano stitch /path/to/DCIM --out output`. See
[docs/your-own-photos.md](docs/your-own-photos.md) for options, privacy notes and troubleshooting.

## How it works

The full write-up, with the bundle-adjustment cost function and a figure for each stage, is in
**[docs/algorithm.md](docs/algorithm.md)**. In short:

```mermaid
flowchart LR
    subgraph G[" Geometry "]
        direction TB
        A[JPEGs + gimbal XMP] --> B[Group into sets]
        B --> C[RootSIFT features]
        C --> D[Guided matching<br/>ratio test + MAGSAC++]
        D --> E[Bundle adjustment<br/>rotation + drift]
    end
    subgraph P[" Photometry "]
        direction TB
        F[Exposure gains] --> F2[White balance]
        F2 --> F3[Vignetting curve]
    end
    subgraph C2[" Compositing "]
        direction TB
        S[Graph-cut seams] --> H[Multi-band blend]
        H --> I[Zenith fill<br/>sky prior + membrane]
        I --> J[Tone map + dither]
        J --> K[GPano JPEG<br/>+ little planet]
    end
    G --> P --> C2
```

1. **Metadata and grouping.** Gimbal yaw/pitch/roll from DJI's XMP gives each frame a starting
   orientation good to a few degrees. Mixed folders are split into sets by time, GPS, altitude and
   repeated directions, and duplicate frames are dropped.
2. **Features and matching.** RootSIFT, exact nearest neighbours, Lowe's ratio test, a guided
   filter from the gimbal prior and a MAGSAC++ homography check.
3. **Bundle adjustment.** My own Levenberg-Marquardt solver on SO(3) with analytic Jacobians
   (checked against finite differences in the tests) and a Cauchy loss. It solves a rotation per
   photo, the focal length, two distortion terms and, when it lowers the error, each photo's
   camera centre plus the height of a ground plane, which is what removes drift doubling.
4. **Photometry.** Per-photo exposure, white balance and a shared vignetting curve, fitted in
   linear light over the overlaps.
5. **Seams.** Alpha-expansion graph cuts on a periodic equirect grid, weighted by true edge length
   on the sphere. `--debug` writes the overlay below.
6. **Blending.** Laplacian pyramids in log radiance on a canvas that wraps at ±180°.
7. **Zenith fill.** A membrane fill in a pole-centred projection, seeded with a cloud-rejecting
   sky prior so clouds at the edge of coverage don't bloom up into the dome.
8. **Output.** Tone balance, a highlight shoulder, dithered 8-bit, and GPano XMP written straight
   into the JPEG.

![Graph-cut seams: each photo's region tinted a different colour, seams in white](docs/seams.jpg)

Every stitch also writes a little-planet render:

<img src="docs/synthetic-planet.jpg" width="420" alt="Little-planet render of the stitched synthetic panorama">

**The viewer** ([`viewer/index.html`](src/spherepano/viewer/index.html)) is one static HTML file
using plain WebGL 2, with no dependencies. A single fragment shader casts a ray per pixel through a
projection that blends continuously from rectilinear to stereographic, so the little-planet swoop
is one animated parameter. `sphere-pano view` serves only the requested panorama, never the
folder around it.

## Performance

Measured on an M-series Mac with the synthetic set (23 photos, 640 × 480 px):

| Run | Wall time | Peak memory |
|---|---|---|
| `demo` (render + stitch at 2,048 px + score) | about 22 s | 1.8 GB |
| `demo --compare` (four stitches) | about 49 s | 2.0 GB |
| `stitch --width 8192` | about 27 s | 5.2 GB |

Native-resolution output of a real 12 MP set is about 17,000 × 8,700 px and needs roughly 18 GB of
RAM, so the output width is capped automatically on machines with less memory. I haven't timed a
12 MP set for this page, because the only ones I have are my own geotagged flights.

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

### Working with me on this kind of thing

If you have drone or 360 imagery that needs stitching, here is what a job usually looks like. I'd
need the raw frames straight off the card, with their metadata intact, and a note on the drone
model. You'd get GPano-tagged equirect JPEGs that any 360 host accepts, little-planet renders, a
copy of the viewer you can put on a static site, and a batch script for future flights. The usual
adaptations are reading another manufacturer's gimbal metadata, branding the viewer, and tuning
the sky fill or tone for a particular look. You can find me through my GitHub profile,
[@nireson](https://github.com/nireson).

## Architecture and stack

Python 3.11+, NumPy, OpenCV (SIFT, MAGSAC++, remapping, pyramids), PyMaxflow (graph cuts),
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
  evaluate.py     scoring a stitch against the scene (PSNR, orientation, drift); OpenCV baseline
  viewer/         WebGL 2 viewer (index.html) and a tiny localhost server
  cli.py          sphere-pano scan | stitch | demo | view
scripts/
  make_demo.sh    regenerate everything in docs/ (figures, results.json, sample report, viewer still, demo.webp)
  make_figures.py figures, results.json and the sample report from one demo --compare run
  make_demo.py    records the viewer animation frame by frame in headless Chrome (Playwright)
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
* the sky fill: a smooth zenith, clouds at the coverage edge not blooming into the dome, and a
  partial set (a missing horizon sector) neither dragging black into the sky nor going unreported;
* CLI argument checks (bad widths, out-of-range values, missing paths, duplicate photos, too few
  photos, a `view` target that is not a JPEG);
* the viewer server (only the requested file is served, busy ports fall back to a free one) and a
  check that the viewer's CSS cannot keep a hidden overlay on screen.

The suite takes about 25-40 s on an M-series Mac. CI runs ruff, the tests and the demo on Ubuntu.
I run the same checks on macOS locally.

## Limitations

* Built for sphere panoramas shot from one spot. It is not a general structure-from-motion tool
  and does not handle a moving camera or photos without gimbal metadata.
* Parallax is modelled for a flat ground plane only. Tall objects close to the drone can still
  double.
* The sky above the top row of photos is invented by the fill: the clear-sky colour around it,
  continued with the sky's own gradient. That looks right for clear or evenly overcast skies. Under
  broken cloud the dome is plainly cloudless, and the clouds fade out at the coverage edge.
* A partial set (dropped frames, an interrupted shoot) leaves its missing sector black, with a
  warning. I'd rather show the gap than invent half a landscape.
* The scores above come from a synthetic scene. It has drift, noise and exposure changes, but no
  moving water, lens flare, rolling shutter or trees in the wind.
* Native-resolution output of a 12 MP set is about 17,000 x 8,700 px and needs roughly 18 GB of
  RAM. The output width is capped automatically on machines with less memory.
* The viewer loads the whole image as one texture and downsizes anything wider than the GPU's
  texture limit (often 16,384 px). Use the `*_preview.jpg` for sharing on the web.

## License

MIT, copyright 2026 Nelson Ireson. See [LICENSE](LICENSE).
