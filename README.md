# sphere-pano-stitcher

[![CI](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml/badge.svg)](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Turns the 20-30 photos of a drone sphere panorama into one 360° equirectangular JPEG, tagged with
the GPano metadata Facebook, Google Photos and other 360 viewers look for, plus a little-planet
render. Under the hood: RootSIFT matching, a bundle adjuster I wrote from scratch that also solves
for the drone's drift between shots, graph-cut seams, multi-band blending and a WebGL viewer. It is
classical computer vision throughout, with no ML models.

<img src="docs/demo.webp" width="800" alt="The WebGL viewer: looking around a stitched synthetic panorama, then swooping into the little-planet view and back">

*The bundled viewer showing a default `sphere-pano stitch` of the synthetic shoot. Regenerate with
`scripts/make_demo.sh`.*

I shoot sphere panoramas with a drone, and the quick stitchers I tried treat a shoot like that as a
camera spinning in place. A drone isn't one: it drifts in the wind between shots, and that drift
misregisters the ground. This pipeline solves for it, and the demo below measures how much that
matters against a scene where the right answer is known.

[Results](#results-on-a-synthetic-shoot-with-known-ground-truth) ·
[OpenCV comparison](#compared-with-opencvs-stock-stitcher) ·
[Drift study](#what-modelling-drift-fixes) ·
[Seams and blending](#what-seams-and-blending-fix) ·
[Quickstart](#quickstart) · [How it works](#how-it-works) ·
[Full write-up](docs/algorithm.md) ·
[Working with me](#working-with-me-on-this-kind-of-thing)

## Results on a synthetic shoot with known ground truth

Every image on this page is synthetic. Real drone photos carry GPS coordinates, so none are
committed here. Instead, `sphere-pano demo` renders a 23-photo sphere shoot of a procedural scene
(fields, a road grid, buildings, clouds) through the same pattern a DJI drone flies. Each frame
gets realistic gimbal noise (about 2° of error), its own auto exposure (±0.6 stops) and **camera
drift**: the virtual drone wanders up to 0.4 m between shots, 50 m above flat ground. The demo then
stitches the photos and scores the result against the scene rendered directly.

| | Orientation error (median) | PSNR, ground | PSNR, all photographed pixels |
|---|---|---|---|
| Gimbal angles only, no bundle adjustment | 2.12° | 20.3 dB | 21.0 dB |
| Bundle adjustment, rotation-only camera model | 0.119° | 31.9 dB | 32.3 dB |
| **Full pipeline (rotation + drift model)** | **0.027°** | **34.0 dB** | **33.7 dB** |

From [`docs/results.json`](docs/results.json). Matching uses exact nearest neighbours and a seeded
MAGSAC++, so `uv run sphere-pano demo --compare` gives these same numbers on every run on my Mac.
Other platforms and OpenCV builds may differ in the last digit. This is the report block from the
run that made the figures:

```
Results (full pipeline)
  reprojection error      median 0.58 px, rms 0.92 px over 3,480 matches
  orientation error       median 0.027 deg, max 0.061 deg (gimbal: 2.12 deg, 77x better)
  drift model             chosen; 15 ground-facing photos placed within 5 cm rms (true drift 31 cm)
  PSNR vs. ground truth   33.7 dB photographed area, 34.0 dB ground
```

The drift model is chosen automatically because it lowers the reprojection error, and it recovers
the positions of the 15 ground-facing photos to a few centimetres.

<img src="docs/orientation-error.svg" width="760" alt="Orientation error per photo on a log scale: gimbal angles around 0.5 to 5 degrees, bundle-adjusted orientations around 0.01 to 0.06 degrees">

**Stitched output:**

<img src="docs/synthetic-equirect.jpg" width="800" alt="Stitched equirectangular panorama of the synthetic scene">

**Ground truth** (the scene rendered directly, in the same frame and through the same tone curve):

<img src="docs/synthetic-ground-truth.jpg" width="800" alt="The synthetic scene rendered directly">

No photo covers the sky more than about 45° above the horizon, as on a real drone shoot, so the
clear dome at the top of the stitched image is filled in, not recovered. The clouds fade out over
the last 10° below that edge, along an irregular front, instead of stopping on one straight line.
The filled region is left out of the scores, which is also why the truth has clouds up to the
zenith and the stitch doesn't.

### Compared with OpenCV's stock stitcher

The free, obvious alternative is `cv2.Stitcher`. Here it is on the same 23 photos (PANORAMA mode,
its default spherical warper, graph-cut seams and multi-band blending, wave correction off because
it assumes a level horizontal sweep):

![OpenCV's cv2.Stitcher output, a bell-shaped warped mosaic with black corners, next to this pipeline's full equirectangular panorama](docs/opencv-baseline.jpg)

It finishes in about 4 s and produces a 2,762 × 1,382 mosaic that is 43 % empty, bent into an arch
around the nadir, with no wrap at ±180° and no zenith. That isn't a bug in OpenCV. Its stitcher is
built for horizontal sweeps and ignores the gimbal metadata, so it has no idea the photos form a
sphere. Nothing in it can be loaded into a 360 viewer, which is why there is no PSNR for it.

The tools a drone photographer would actually reach for are Hugin and PTGui. Both find control
points, optimise the camera orientations and lens, and blend along seams, and both can be seeded
with the gimbal angles. Both assume one camera rotating about a fixed point by default. Hugin can
go further: its optimiser has per-image translation (TrX/TrY/TrZ) and a plane orientation, so
camera position against a plane can be solved there too, but you set that up by hand, it is aimed
at flat mosaics, and nothing ties it to the drone's barometer track. PTGui's viewpoint correction
is meant for a single handheld shot of the floor. What this pipeline does differently is pick the
drift model automatically when the reprojection error says it is needed, hold it to the
altitude/GPS prior, and score the result against ground truth, which the next section shows. I
haven't scored Hugin on this shoot; it isn't installed on the machine that made these figures.

### What modelling drift fixes

At the default 0.4 m of drift the gap is about 2 dB on the ground. It grows with the drift. This
sweep renders the same shoot with the drone wandering further each time and stitches it with both
camera models:

<img src="docs/drift-sweep.svg" width="760" alt="Line charts: as drift grows from 0 to 1.5 m, the rotation-only stitch falls from 34.1 to 25.9 dB ground PSNR and its orientation error rises from 0.036 to 0.411 degrees, while the drift model stays at 33.6 to 34.2 dB and 0.027 to 0.036 degrees">

| Drift (largest offset) | Rotation-only: ground PSNR, orientation error | Drift model: ground PSNR, orientation error |
|---|---|---|
| 0 m (perfect hover) | 34.1 dB, 0.036° | 34.1 dB, 0.036° |
| 0.4 m (demo default) | 31.9 dB, 0.119° | 34.0 dB, 0.027° |
| 0.8 m | 29.0 dB, 0.237° | 33.6 dB, 0.029° |
| 1.5 m | 25.9 dB, 0.411° | 34.2 dB, 0.033° |

With no drift the two models give the same result, because the drift model isn't chosen. With
drift, a rotation-only solve can't explain the ground parallax, so it bends every orientation a
little to split the difference and the ground lands in the wrong place. Here is the patch of road
where that is worst, from the 1.5 m run, zoomed 3×, with error maps:

![Ground truth, rotation-only stitch and drift-model stitch of the same patch of road at 1.5 m drift: the rotation-only road sits visibly higher, and its error map lights up along every edge](docs/drift-crop.jpg)

The graph-cut seams hide most of this from a casual look: they route around the places where the
photos disagree, so you get a road that is in the wrong place rather than a doubled one. The error
maps show it plainly.

### What seams and blending fix

On the standard shoot the photos agree almost everywhere once they're aligned, so the compositing
hardly moves the score. The difference shows up when the photos disagree, which in a real shoot
means things that move. A sphere set takes a minute or two, and distant clouds cross several
degrees of sky in that time. So I also rendered the shoot with the clouds drifting 8° from the
first frame to the last, and scored the sky against the clouds as they were at each photo's
moment: every 3° patch of sky is compared with all 23 moments and keeps its best match. A patch
taken whole from one photo matches its own moment; a ghost (two cloud positions averaged, or a
seam through a moving cloud) matches none of them.

| Compositing (same alignment) | PSNR, ground | PSNR, photographed | Moving clouds: ghosted sky |
|---|---|---|---|
| Feather blend, no seams | 34.1 dB | 33.9 dB | 2.9 % |
| Multi-band along nearest-centre seams | 34.0 dB | 33.7 dB | 3.7 % |
| **Graph-cut seams + multi-band (default)** | **34.0 dB** | **33.7 dB** | **2.4 %** |

"Ghosted" means a patch further than 8 levels (mean absolute error) from every moment. On a still
scene the feather blend even scores a little higher, because averaging photos cancels some noise.
With moving clouds the graph cut ghosts least, but the margin is modest on this scene: its clouds
are soft-edged, so a double image of them is faint. Crisper moving things (boats, cars, people)
would widen the gap; I haven't measured that.

<img src="docs/blend-ablation.jpg" width="100%" alt="Moving clouds composited three ways with an error map under each: the feather blend and the nearest-centre seams leave a doubled cloud edge that lights up in the error map; graph-cut seams plus multi-band leave the least error">

*Top: the same patch of sky from each composite, with one mild contrast stretch applied to all
three. Bottom: each patch's error against the nearest moment of the shoot (the inferno scale
saturates at 42 levels). The nearest-centre seam runs down through the left cloud and leaves a
doubled edge; the feather blend smears the same edge; the graph cut takes the cloud from one
photo. Both comparison modes are available on any set with `stitch --blend feather` and
`stitch --seams nearest`.*

## Why I built this

The artefacts I kept seeing in drone sphere stitches were misregistered ground, brightness bands
between frames, a line where the image wraps around, and a smeared patch over the zenith. Each of
those has a known cause and a
known fix in the computer-vision literature (the references are at the end of
[docs/algorithm.md](docs/algorithm.md)), so I wrote a pipeline that deals with them one at a time.
The part that goes beyond the textbook recipe is the drift model above.

It works with DJI sphere panoramas (it reads the `drone-dji` XMP metadata DJI writes into every
frame) and with any photo set that carries the same gimbal yaw/pitch/roll tags. **Those gimbal tags
are required**: a phone or other-brand set without them is rejected at scan time with "no gimbal
angles in XMP". There is no features-only fallback yet.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Python 3.11+ (3.12 by default via `.python-version`) and
all dependencies are pinned in `uv.lock` and installed automatically.

```bash
gh repo clone nireson/sphere-pano-stitcher && cd sphere-pano-stitcher
uv sync

# unit + end-to-end tests (about 30-45 s)
uv run pytest
# synthetic shoot -> stitch -> accuracy report (about 25 s)
uv run sphere-pano demo
# also gimbal-only, rotation-only, naive seams, feather blend, OpenCV (about 65 s)
uv run sphere-pano demo --compare
# open the result in the WebGL 360 viewer
uv run sphere-pano view demo-output/stitched/synthetic_360_2048x1024.jpg
```

`--drift 0` gives a drone that hovers perfectly. The drift model is then not chosen.

Your own photos: `uv run sphere-pano stitch /path/to/DCIM --out output`. See
[docs/your-own-photos.md](docs/your-own-photos.md) for options, privacy notes and troubleshooting.

## How it works

The full write-up, with the bundle-adjustment cost function and figures for matching, alignment,
seams and blending, is in **[docs/algorithm.md](docs/algorithm.md)**. In short:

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
   camera centre plus the height of a ground plane, which is what removes the drift error.
4. **Photometry.** Per-photo exposure, white balance and a shared vignetting curve, fitted in
   linear light over the overlaps.
5. **Seams.** Alpha-expansion graph cuts on a periodic equirect grid, weighted by true edge length
   on the sphere. `--debug` writes the overlay below.
6. **Blending.** Laplacian pyramids in log radiance on a canvas that wraps at ±180°.
7. **Zenith fill.** A membrane fill in a pole-centred projection, seeded with a cloud-rejecting
   sky prior so clouds at the edge of coverage don't bloom up into the dome. If upper-row photos
   are missing, the fill reaches down to the row below and fades in along the real coverage edge.
8. **Output.** Tone balance, a highlight shoulder, dithered 8-bit, and GPano XMP written straight
   into the JPEG.

![Graph-cut seams: each photo's region tinted a different colour, seams in white](docs/seams.jpg)

*Each colour is the photo that supplied that region; the white lines are the graph-cut seams.
The untinted sky at the top is the zenith fill, not a photo, and the wide band along the bottom is
the single straight-down photo. Written by `stitch --debug`.*

<img src="docs/fill.jpg" width="100%" alt="Three views looking straight up: the black hole the photos leave around the zenith, the same sky filled from the sky prior, and a set with five upper photos removed, filled without a hard edge">

*Looking straight up. Left: the hole above the top row. Middle: the default fill. Right: the same
shoot with five of the eight upper photos removed; the fill reaches down to the row below in
those directions and fades in along the actual coverage edge.*

<table><tr>
<td width="38%"><img src="docs/synthetic-planet.jpg" alt="Little-planet render of the stitched synthetic panorama"></td>
<td><img src="docs/viewer.jpg" alt="The WebGL viewer halfway between the normal view and the little planet, with the file name chip, the help pill and the toolbar"></td>
</tr><tr>
<td><em>The little planet written with every stitch.</em></td>
<td><em>The bundled viewer, caught halfway into its little-planet projection.</em></td>
</tr></table>

**The viewer** ([`viewer/index.html`](src/spherepano/viewer/index.html)) is one static HTML file
using plain WebGL 2, with no dependencies. A single fragment shader casts a ray per pixel through a
projection that blends continuously from rectilinear to stereographic, so the little-planet swoop
is one animated parameter. `sphere-pano view` serves only the requested panorama, never the
folder around it.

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

### Putting a result on a web page

The viewer is one static HTML file that loads the image named in `?src=`. Copy
[`src/spherepano/viewer/index.html`](src/spherepano/viewer/index.html) next to the panorama on
any static host (GitHub Pages, S3, a plain web server) and embed it:

```html
<iframe src="/tour/index.html?src=pano_8192x4096.jpg"
        width="100%" height="480" style="border:0" allowfullscreen
        title="360° view of the site"></iframe>
```

### Working with me on this kind of thing

If you have drone or 360 imagery that needs stitching, here is what a job usually looks like. You
send the raw frames straight off the card, with their metadata intact, and tell me the drone
model. The stitch itself is quick (about 32 s at 8192 px for the 23-frame 12 MP synthetic set
below, on a laptop), so most of the time goes into checking the result and tuning it. What you
get back:

* equirectangular JPEGs tagged with the GPano metadata 360 hosts such as Facebook look for
* the viewer set up on your site, with an embed like the one above
* a little-planet render of each sphere, for social posts
* a batch script for future flights, so the next card can be done without me

The usual adaptations are reading another manufacturer's gimbal metadata, branding the viewer,
and tuning the sky fill or tone for a particular look. You can find me through my GitHub profile,
[@nireson](https://github.com/nireson).

## Limitations

* Built for sphere panoramas shot from one spot. It is not a general structure-from-motion tool
  and does not handle a moving camera or photos without gimbal metadata.
* All photos of a set must be the same size. A resized or re-exported frame starts a separate
  set, and `scan` names the photos whose size differs.
* Parallax is modelled for a flat ground plane only. Tall objects close to the drone can still
  double.
* The sky above the top row of photos is invented by the fill: the clear-sky colour around it,
  continued with the sky's own gradient. That looks right for clear or evenly overcast skies. Under
  broken cloud the dome is plainly cloudless, and the clouds thin out over the last 10° of
  coverage. The sky prior's thresholds were tuned on the synthetic sky; I haven't checked them on
  sunset or heavy overcast.
* When some upper-row photos are missing (skipped or rejected shots), the sky in those directions
  is filled down to the row below, and `stitch` warns that the upper row is incomplete. It fades
  without a hard edge, but it is invented sky, not photographed.
* A partial set (dropped frames, an interrupted shoot) leaves its missing sector black, with a
  warning. I'd rather show the gap than invent half a landscape. Gaps thinner than about 5° are
  filled from their surroundings.
* The scores above come from a synthetic scene. It has drift, noise and exposure changes, but no
  moving water, lens flare, rolling shutter or trees in the wind.
* Native-resolution output of a 12 MP set is about 17,300 × 8,650 px and needs roughly 18 GB of
  RAM. The output width is capped automatically on machines with less memory. The 12 MP timing
  above is from a synthetic set; I haven't published a real one because my own flights are
  geotagged.
* By default the output is normalised to a mid-grey key and then lifted so highlights reach white.
  That suits most skies; `--keep-exposure` keeps the photos' own brightness instead, and `--ev`
  shifts either one.
* The viewer loads the whole image as one texture and downsizes anything wider than the GPU's
  texture limit (often 16,384 px). Use the `*_preview.jpg` for sharing on the web.

## Performance

Measured on an M-series Mac (wall time and peak resident memory from `/usr/bin/time -l`):

| Run | Photos | Wall time | Peak memory |
|---|---|---|---|
| `demo` (render + stitch at 2,048 px + score) | 23 × 0.3 MP | about 22 s | 1.8 GB |
| `demo --compare` (five stitches + OpenCV) | 23 × 0.3 MP | about 64 s | 2.0 GB |
| `stitch --width 8192` | 23 × 0.3 MP | about 27 s | 5.2 GB |
| `stitch --width 8192` | **23 × 12 MP** (4000 × 3000) | **about 32 s** | **7.5 GB** |

The 12 MP row is the same synthetic shoot rendered at 4000 × 3000 px with the drift on
(`synthetic.write_shoot(width=4000, height=3000, drift_m=0.4)`), so it's still synthetic, but the
photos are full size and the matching, alignment, seams and blend run on 12 MP inputs. It aligned
all 23 photos with the drift model at a median reprojection error of 1.7 px. Rendering that shoot
takes about 6 minutes on one core and 0.6 GB, because the scene is ray-cast per pixel; that is a
cost of the demo, not of stitching. The machine was running other jobs at the same time, so treat
the times as upper bounds.

Native-resolution output of a 12 MP set is about 17,300 × 8,650 px and needs roughly 18 GB of
RAM, so the output width is capped automatically on machines with less memory.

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
  blend.py        periodic multi-band blending (and a feather blend for comparisons)
  fill.py         zenith/nadir hole fill
  output.py       GPano XMP + EXIF JPEG writer, little planet
  pipeline.py     end-to-end stitch()
  synthetic.py    ground-truth scene (sky at infinity, ground plane) + drifting-drone shoot
  evaluate.py     scoring a stitch against the scene (PSNR, orientation, drift); OpenCV baseline
  viewer/         WebGL 2 viewer (index.html) and a tiny localhost server
  cli.py          sphere-pano scan | stitch | demo | view
scripts/
  make_demo.sh    regenerate docs/ (figures, results, report, stills, demo.webp)
  make_figures.py figures, results.json and the report from one demo --compare run
  make_demo.py    records the viewer animation in headless Chrome (Playwright)
tests/            geometry, bundle adjustment, round trip, end to end, drift, CLI, viewer
```

## Tests

`uv run pytest` runs 70 tests in about 30-45 s on an M-series Mac. CI runs ruff, the tests and the
demo on Ubuntu, and I run the same checks on macOS locally.

<details>
<summary>What the tests cover</summary>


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
  partial set (a missing horizon sector) neither dragging black into the sky nor going unreported,
  thin gaps filled while a whole missing frame stays black, and missing upper-row photos fading
  into the fill without the hard edge the cap's rim used to cut;
* the comparison composites (feather blend, nearest-centre seams) running end to end;
* CLI argument checks (bad widths, out-of-range values, missing paths, duplicate photos, too few
  photos, a `view` target that is not a JPEG, a mistyped huge `--width`), truncated JPEGs from an
  interrupted card copy, and a resized frame being named as the reason a set was split;
* the viewer server (only the requested file is served, HEAD works, busy ports fall back to a free
  one) and a check that the viewer's CSS cannot keep a hidden overlay on screen;
* the default tone curve keeping white clouds white, an unwritable output folder giving a plain
  error, and repeated scan warnings being collapsed into one line.

</details>

## License

MIT, copyright 2026 Nelson Ireson. See [LICENSE](LICENSE).
