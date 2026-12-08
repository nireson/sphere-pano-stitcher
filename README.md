# sphere-pano-stitcher

Turns the 20-30 photos of a drone sphere panorama into one 360° equirectangular JPEG (tagged so
Facebook, Google Photos and other 360 viewers treat it as a photo sphere) plus a little-planet
render, using feature matching, a custom bundle adjuster, graph-cut seams and multi-band blending.

<!-- TODO(demo): record docs/demo.gif. Run `uv run sphere-pano demo`, then
     `uv run sphere-pano view demo-output/stitched/synthetic_360_2048x1024.jpg`, and screen-record
     ~10 s of the viewer: drag around, press P for the little-planet swoop, press P again.
     Keep it under 1 MB (e.g. 800 px wide, 12 fps, via ffmpeg + gifski). Then replace the
     still images below with: ![demo](docs/demo.gif) -->

| Stitched from 23 synthetic photos | Little planet |
|---|---|
| ![Stitched equirectangular panorama of the synthetic test scene](docs/synthetic-equirect.jpg) | ![Little-planet render of the same panorama](docs/synthetic-planet.jpg) |

*Output of `sphere-pano demo`: a synthetic scene rendered from 23 noisy "gimbal" orientations and
stitched back together. The sky above the top row of photos is filled in, as it would be for a
real drone shoot. The ground truth is in [docs/synthetic-ground-truth.jpg](docs/synthetic-ground-truth.jpg).*

## Why I built this

I shoot sphere panoramas with a drone. Most quick stitchers treat a shoot like that as a camera
spinning in place and feather every photo into its neighbours. On drone sets that leaves doubled
trees and broken roads on the ground, brightness bands between frames, a line where the image wraps
around, and a smeared patch over the zenith. Each of those has a known cause and a known fix in the
computer-vision literature, so I wrote a pipeline that deals with them one at a time. The most
unusual part is that it models the drone's drift in the wind between shots instead of assuming it
holds still, which is where most of the ground-level doubling comes from.

It works with DJI sphere panoramas (it reads the `drone-dji` XMP metadata DJI writes into every
frame) and with any photo set that carries the same gimbal yaw/pitch/roll tags.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Python 3.11+ (3.12 by default via `.python-version`) and
all dependencies are pinned in `uv.lock` and installed automatically.

```bash
git clone <this repo> && cd sphere-pano-stitcher
uv sync

uv run pytest                 # unit + end-to-end tests (~10 s)
uv run sphere-pano demo       # synthetic shoot -> stitch -> accuracy report (~15 s)
uv run sphere-pano view demo-output/stitched/synthetic_360_2048x1024.jpg   # WebGL 360 viewer
```

The demo prints how well it recovered the camera orientations it was not told (exact numbers vary a
little between platforms and OpenCV builds):

```
reprojection error      median 0.78 px, rms ~1.1 px over ~1720 matches
orientation error       median ~0.05 deg, max ~0.12 deg (gimbal prior: median 2.22 deg)
```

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

1. **Metadata and grouping.** Every frame's gimbal yaw/pitch/roll gives a starting orientation
   good to a few degrees. Mixed folders are split into panorama sets by capture time, GPS
   distance, altitude and repeated directions.
2. **Features and matching.** SIFT on a contrast-equalised image, converted to RootSIFT. Only
   pairs whose prior orientations overlap are matched. Matches must pass Lowe's ratio test, land
   near where the gimbal prior predicts, and agree on a homography under MAGSAC++. Sky matches
   between frames taken more than a few seconds apart are dropped, because clouds move.
3. **Bundle adjustment** ([`bundle.py`](src/spherepano/bundle.py)). A Levenberg-Marquardt solver
   with analytic Jacobians and a Cauchy robust loss (IRLS weights), written from scratch on
   NumPy. Unknowns: a rotation per photo (on SO(3), via the left Jacobian), focal length, two
   radial distortion terms and, optionally, each photo's camera **position** plus a ground plane.
   A hovering drone drifts 0.2-0.6 m between shots, which shows up as parallax on the ground and
   cannot be explained by rotations alone. Gaussian priors tie rotations to the gimbal, positions
   to the GPS/barometer track, and a gauge term pins the mean position. It runs in three stages
   (rotation only, then rotation vs. drift model chosen by error, then prune and polish) and finally
   re-levels the horizon against the average gimbal tilt.
4. **Photometric model.** Drones auto-expose every frame, sometimes stops apart. A robust linear
   least-squares fit over the overlaps solves per-photo exposure, per-channel white balance and a
   shared radial vignetting curve in linear light, with the EXIF exposure as a prior.
5. **Seams.** Alpha-expansion graph cuts (PyMaxflow) on a periodic equirect grid: the data term
   prefers photo centres and avoids blown highlights and crushed shadows, the smoothness term is
   the colour disagreement across the cut, weighted by true edge length on the sphere. Seams end
   up in places where the photos agree.
6. **Blending.** Laplacian-pyramid blending in log radiance on a canvas that wraps at ±180°, so
   there is no line where the image's left and right edges meet.
7. **Hole fill.** The sky above the top row is reprojected into a pole-centred image, filled with
   a coarse-to-fine harmonic (membrane) interpolation plus a little mirrored cloud detail, and
   feathered back in.
8. **Output.** Edge-aware sky/ground tone balance, a soft highlight shoulder, dithered 8-bit
   quantisation, then GPano XMP and EXIF written straight into the JPEG segments.

## Architecture and stack

Python 3.11+, NumPy, OpenCV (SIFT, FLANN, MAGSAC++, remapping, pyramids), PyMaxflow (graph cuts),
Pillow (EXIF). The viewer is a single static HTML file with plain WebGL 2 and no dependencies.

```
src/spherepano/
  metadata.py     XMP/EXIF parsing, set grouping, sphere coverage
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
  synthetic.py    ground-truth scene + shoot generator for tests and the demo
  viewer/         WebGL 2 viewer (index.html) and a tiny localhost server
  cli.py          sphere-pano scan | stitch | demo | view
tests/            geometry, BA convergence + Jacobian checks, round trip, end to end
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
  recovered exposure differences, GPano tags, sky fill, and the CLI.

CI runs ruff, the tests and the demo on Ubuntu and macOS.

## Limitations

* Built for sphere panoramas shot from one spot. It is not a general structure-from-motion tool
  and does not handle a moving camera or photos without gimbal metadata.
* Parallax is modelled for the ground only. Tall objects close to the drone can still double.
* The sky above the top row of photos is invented by the fill. It looks plausible for clear or
  evenly clouded skies, less so for sharp cloud edges.
* Native-resolution output of a 12 MP set is about 17,000 x 8,700 px and needs roughly 18 GB of
  RAM; the output width is capped automatically on machines with less memory.
* The viewer loads the whole image as one texture and downsizes anything wider than the GPU's
  texture limit (often 16,384 px). Use the `*_preview.jpg` for sharing on the web.
* The synthetic tests check geometry and exposure against ground truth, but they cannot
  reproduce everything about real drone photos (wind drift, moving water, lens flare).

## License

MIT, copyright 2026 Nelson Ireson. See [LICENSE](LICENSE).
