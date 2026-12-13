# Results on the synthetic shoot (known ground truth)

Every image on this page is **synthetic**. The real drone capture is in the
[README](../README.md); the benchmark cut from CC0 panoramas is in [derived-sets.md](derived-sets.md). The synthetic scene stays because it
is the only place with exact ground truth for camera drift and for moving clouds, which a single
real panorama cannot provide.

`sphere-pano demo` renders a 23-photo sphere shoot of a procedural scene (fields, a road grid,
buildings, clouds) through the same pattern a DJI drone flies. Each frame gets gimbal noise (about
2° of error), its own auto exposure (±0.6 stops) and **camera drift**: the virtual drone wanders
up to 0.4 m between shots, 50 m above flat ground. The demo then stitches the photos and scores
the result against the scene rendered directly.

| | Orientation error (median) | PSNR, ground | PSNR, all photographed pixels |
|---|---|---|---|
| Gimbal angles only, no bundle adjustment | 2.12° | 20.3 dB | 21.1 dB |
| Bundle adjustment, rotation-only camera model | 0.119° | 31.9 dB | 32.4 dB |
| **Full pipeline (rotation + drift model)** | **0.027°** | **34.0 dB** | **33.8 dB** |

From [`results.json`](results.json), written with the figures by `scripts/make_demo.sh` from one
`demo --compare` run; `uv run sphere-pano demo --compare` prints the same numbers. Matching uses exact nearest neighbours and a seeded
MAGSAC++, so the run gives these same numbers every time on my Mac; other platforms and OpenCV
builds may differ in the last digit. The report block from that run is in
[`demo-report.txt`](demo-report.txt) ([terminal capture](cli-demo-report.png)): median reprojection error 0.58 px over 3,480 matches, and
the 15 ground-facing photos placed within 5 cm rms (true drift 31 cm). The drift model is chosen
automatically because it lowers the reprojection error.

<img src="orientation-error.svg" width="760" alt="Synthetic shoot: orientation error per photo on a log scale, gimbal angles around 0.5 to 5 degrees, bundle-adjusted orientations around 0.01 to 0.06 degrees">

**Stitched output** (synthetic):

<img src="synthetic-equirect.jpg" width="800" alt="Stitched equirectangular panorama of the synthetic scene">

**Ground truth** (the synthetic scene rendered directly, same frame, same tone curve):

<img src="synthetic-ground-truth.jpg" width="800" alt="The synthetic scene rendered directly">

No photo covers the sky more than about 45° above the horizon, as on a real drone shoot, so the
clear dome at the top of the stitch is filled in, not recovered, and is left out of the scores.

## Compared with OpenCV's stock stitcher (synthetic)

`cv2.Stitcher` on the same 23 synthetic photos (PANORAMA mode, spherical warper, graph-cut seams,
multi-band blending, wave correction off because it assumes a level horizontal sweep):

![Synthetic shoot: OpenCV's cv2.Stitcher output, a bell-shaped warped mosaic with black corners, next to this pipeline's full equirectangular panorama](opencv-baseline.jpg)

It finishes in about 4 s and produces a 2,762 × 1,382 mosaic that is 43 % empty, with no wrap at
±180° and no zenith. That isn't a bug in OpenCV: its stitcher is built for horizontal sweeps and
ignores the gimbal metadata. The same comparison on a real derived set is
[`eyrieux-opencv.jpg`](eyrieux-opencv.jpg) (19 % empty).

Hugin and PTGui are the tools a drone photographer would reach for. Both can be seeded with the
gimbal angles and both assume one camera rotating about a fixed point by default. Hugin's
optimiser does have per-image translation and a plane orientation, but you set that up by hand.
What this pipeline adds is choosing the drift model automatically when the reprojection error
calls for it and holding it to the altitude prior. I haven't scored Hugin on this shoot.

## What modelling drift fixes (synthetic)

At the default 0.4 m of drift the gap is about 2 dB on the ground, and it grows with the drift:

<img src="drift-sweep.svg" width="760" alt="Synthetic shoot: as drift grows from 0 to 1.5 m, the rotation-only stitch falls from 34.1 to 25.9 dB ground PSNR and its orientation error rises from 0.036 to 0.411 degrees, while the drift model stays at 33.6 to 34.2 dB and 0.027 to 0.036 degrees">

| Drift (largest offset) | Rotation-only: ground PSNR, orientation error | Drift model: ground PSNR, orientation error |
|---|---|---|
| 0 m (perfect hover) | 34.1 dB, 0.036° | 34.1 dB, 0.036° |
| 0.4 m (demo default) | 31.9 dB, 0.119° | 34.0 dB, 0.027° |
| 0.8 m | 29.0 dB, 0.237° | 33.6 dB, 0.029° |
| 1.5 m | 25.9 dB, 0.411° | 34.2 dB, 0.033° |

With no drift the drift model isn't chosen and the two agree. With drift, a rotation-only solve
can't explain the ground parallax, so it bends every orientation a little and the ground lands in
the wrong place. The patch of road where that is worst, from the 1.5 m run, zoomed 3×:

![Synthetic shoot: ground truth, rotation-only stitch and drift-model stitch of the same patch of road at 1.5 m drift; the rotation-only road sits visibly higher and its error map lights up along every edge](drift-crop.jpg)

Graph-cut seams hide most of this from a casual look: you get a road in the wrong place rather
than a doubled one. The error maps show it.

## What seams and blending fix (synthetic, moving clouds)

On a still scene the compositing hardly moves the score. The difference shows up when photos
disagree, which in a real shoot means things that move. So the shoot is also rendered with the
clouds drifting 8° from the first frame to the last, and every 3° patch of sky is scored against
the clouds as they were at each photo's moment, keeping its best match. A ghost matches none.

| Compositing (same alignment) | PSNR, ground | PSNR, photographed | Moving clouds: ghosted sky |
|---|---|---|---|
| Feather blend, no seams | 34.1 dB | 34.0 dB | 2.7 % |
| Multi-band along nearest-centre seams | 34.0 dB | 33.8 dB | 3.3 % |
| **Graph-cut seams + multi-band (default)** | **34.0 dB** | **33.8 dB** | **2.1 %** |

"Ghosted" means more than 8 levels (mean absolute error) from every moment. The margin is modest
because the synthetic clouds are soft-edged; crisper moving things would widen it, but I haven't
measured that. Method details are in [algorithm.md](algorithm.md#what-seams-and-blending-buy).

<img src="blend-ablation.jpg" width="100%" alt="Synthetic shoot, moving clouds composited three ways with an error map under each: the feather blend and the nearest-centre seams leave a doubled cloud edge; graph-cut seams plus multi-band leave the least error">

## Other synthetic figures

<table><tr>
<td width="38%"><img src="synthetic-planet.jpg" alt="Little-planet render of the stitched synthetic panorama"></td>
<td><img src="viewer.jpg" alt="The WebGL viewer on the synthetic stitch, halfway into its little-planet projection"></td>
</tr><tr>
<td><em>Synthetic: the little planet written with every stitch.</em></td>
<td><em>Synthetic: the viewer halfway into its little-planet projection.</em></td>
</tr></table>

[`demo.webp`](demo.webp) is the round-1 viewer recording of the synthetic stitch. Seams, matches
and the zenith fill on the synthetic shoot are shown in [algorithm.md](algorithm.md).
