# Engineering notes: performance, layout and tests

## Performance

Synthetic runs, measured on an M-series Mac (wall time and peak resident memory from
`/usr/bin/time -l`). The machine was running other jobs at the same time, so treat the times as
upper bounds.

| Run | Photos | Wall time | Peak memory |
|---|---|---|---|
| `demo` (render + stitch at 2,048 px + score) | 23 × 0.3 MP | about 22 s | 1.8 GB |
| `demo --compare` (five stitches + OpenCV) | 23 × 0.3 MP | about 64 s | 2.0 GB |
| `stitch --width 8192` | 23 × 0.3 MP | about 27 s | 5.2 GB |
| `stitch --width 8192` | 23 × 12 MP (4000 × 3000) | about 32 s | 7.5 GB |

Real capture (Apple M4 Max, 128 GB; wall time from `/usr/bin/time -p`, memory not measured):

| Run | Photos | Output | Wall time |
|---|---|---|---|
| `stitch`, native | 33 × 12.6 MP (DJI Air 3S originals) | 17408 × 8704 | 120 s |
| `stitch`, native | 33 × 0.8 MP (`materials/dji-air3s-sphere`) | 4352 × 2176 | 41 s |
| `stitch --width 2048` (the CI step) | 33 × 0.8 MP | 2048 × 1024 | 24 s |

The 12 MP row is the synthetic shoot rendered at 4000 × 3000 px with drift on
(`synthetic.write_shoot(width=4000, height=3000, drift_m=0.4)`). It aligned all 23 photos with the
drift model at a median reprojection error of 1.7 px. Rendering that shoot takes about 6 minutes on
one core, a cost of the demo, not of stitching.

Real derived sets (25 frames of 1344 × 1008, output 4096 px), from `docs/real-results.json` on an
Apple M4 Max (16 CPUs, 128 GB) with other jobs running: 32-36 s per full stitch, and about
14 minutes for `sphere-pano real --compare --parallax-test` over all three scenes. Peak memory was
not measured for those runs.

Native-resolution output of a 12 MP set is about 17,300 × 8,650 px and needs roughly 18 GB of RAM,
so the output width is capped automatically on machines with less memory.

## Layout

Python 3.11+, NumPy, OpenCV (SIFT, MAGSAC++, remapping, pyramids), PyMaxflow (graph cuts), Pillow
(EXIF). The viewer has no dependencies.

```
src/spherepano/
  metadata.py     XMP/EXIF parsing, set grouping, duplicate detection, sphere coverage
  geometry.py     SO(3) exp/log/left Jacobian, camera model, lens distortion, equirect coordinates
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
  evaluate.py     scoring a stitch against the synthetic scene; OpenCV baseline
  materials.py    the CC0 source manifest and the hash-checked downloader (stdlib only)
  derive.py       cutting a seeded drone-style shot set out of an equirectangular panorama
  real.py         derive -> stitch -> score against the source, ablations, results JSON
  viewer/         WebGL 2 viewer (index.html) and a tiny localhost server
  cli.py          sphere-pano scan | stitch | demo | fetch | derive | real | view
scripts/
  fetch_materials.py   standalone downloader (same manifest as `sphere-pano fetch`)
  make_real_demo.sh    fetch, real, real figures and the viewer recording
  make_real_figures.py real-material figures in docs/ from real-output/
  make_demo.sh         synthetic figures, results.json, report and the synthetic viewer recording
  make_figures.py      synthetic figures from one demo --compare run
  make_demo.py         records the viewer in headless Chrome (Playwright); fails on console errors
  stitch-my-photos.sh  stitch a card or folder into ./output
tests/            geometry, bundle adjustment, round trip, end to end, drift, real derived set,
                  fetch, CLI, viewer
```

## Tests

`uv run pytest` runs 93 tests. CI runs ruff, the tests, the synthetic demo and a stitch of the committed
real capture (`materials/dji-air3s-sphere`, 2048 px wide, fails above 1 px median reprojection
error) on Ubuntu, plus a second job that fetches the Eyrieux source (hash-checked, cached) and runs the real-material path
at low resolution. I run the same checks on macOS locally.

What they cover:

* rotation and projection math: yaw/pitch/roll and SO(3) round trips, the left Jacobian, the lens
  distortion inverse (including rays past the point where barrel distortion folds back), pixel and
  equirect round trips;
* the bundle adjuster on synthetic correspondences: convergence from noisy gimbal angles,
  tolerance to 10 % outliers, analytic Jacobians against finite differences for both models, and
  recovery of camera drift from ground parallax;
* a round trip that renders views of a known scene, stitches them and checks the result against
  the scene (PSNR > 30 dB), plus continuity across the ±180° edge;
* the full pipeline on a synthetic shoot with drone-style XMP: orientation error, exposure
  recovery, GPano tags, sky fill, the drift model being chosen and recovering camera positions;
* the real path on a committed 397 KB CC0 derivative (`tests/data/eyrieux_2048x1024.jpg`, no
  EXIF/XMP): gimbal XMP/EXIF round trip on derived frames, noise and exposure ranges, byte-for-byte
  determinism, the flat-ground warp, scoring, and an end-to-end stitch that must beat the gimbal
  angles and score over 28 dB;
* the downloader: HTTP 429 with Retry-After, a hash mismatch deleting the file and failing, and
  SOURCES.md agreeing with the manifest;
* the sky fill, the comparison composites, CLI argument checks, truncated JPEGs, resized frames,
  and the viewer server (only the requested file is served, busy ports fall back).
