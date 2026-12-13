# sphere-pano-stitcher

[![CI](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml/badge.svg)](https://github.com/nireson/sphere-pano-stitcher/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Turns the 20-35 photos of a drone sphere panorama into one 360° equirectangular JPEG, a
little-planet render and a WebGL viewer, using classical computer vision I wrote from scratch:
RootSIFT matching, bundle adjustment that also solves for the drone's drift, graph-cut seams and
multi-band blending. Below, it stitches a sphere I shot with my own drone.

<img src="docs/inlet-360.jpg" width="800" alt="360-degree equirectangular panorama from 47 m over a coastal inlet: a wooded point with a red boathouse and a grey house on the left, open water in the middle, two small wooded islands on the right, an overcast sky with the sun low on the right, and the rocky shore below the drone along the bottom">

*33 raw frames from a DJI Air 3S, stitched with no manual editing. Native output 17408 x 8704;
shown 2560 px wide. [Little planet](docs/inlet-planet.jpg).*

**Live demo: [the 360° viewer](https://nireson.github.io/sphere-pano-stitcher/demo/)**. It is one static page and needs no server.

<img src="docs/cli-stitch.png" width="800" alt="Terminal: sphere-pano stitch on the 33-frame set, with the log showing features, matches, alignment to 1.07 px, exposure gains, seams, blending, the zenith fill and six warnings about upper-row frames with few matches">

*The real run behind the image above: 120 s on an Apple M4 Max.*

[Real capture](#results-on-a-real-drone-capture) · [Quickstart](#quickstart) ·
[How it works](#how-it-works) · [Where it breaks](#where-this-breaks) ·
[Limitations](#other-limitations) · [Adapt it](docs/adapt.md) ·
[Want this for your team?](#want-this-for-your-team)

## Why I built this

Quick stitchers treat a drone sphere as a camera spinning in place. It isn't one: the gimbal
angles are off by a few degrees, every frame has its own exposure, and the drone drifts between
shots. I built a pipeline that fixes each of those and measures each fix.

## Results on a real drone capture

I flew a DJI Air 3S to about 47 m over a coastal inlet and let it shoot its sphere: 33 frames at
4096 x 3072, eight each at +45°, +10°, -25° and -60° of gimbal pitch plus one straight down,
stitched as shot:

| | |
|---|---|
| Wall time, Apple M4 Max | 120 s (alignment 20 s, blending 59 s) |
| Output | 17408 x 8704 equirectangular JPEG, little planet, viewer |
| Matches | 24,097 across 72 photo pairs |
| Reprojection error | median 1.07 px, RMS 1.59 px (2.16 px with a rotation-only model) |
| Largest correction to a gimbal angle | 4.1° |
| Drone drift solved | up to 0.61 m between shots |
| Exposure gains applied | -1.79 to +2.75 stops |
| Horizon levelled by | 2.32° |
| Sky filled, not photographed | within 15.5° of straight up (8.7 % of the image) |

**The hard frames are in the sky, not the water.** Six of the eight +45° frames (an even overcast
deck) found 0-5 matches each, and the tool says so: their placement leans on the gimbal angles.
They stay in the bundle adjustment, held by the gimbal prior, and their seams are not visible at
100 %, partly because a flat grey sky has little to misalign. The
water did better than I expected: the -60° row matched 1,964-3,112 points per frame, and the
weakest water-dominated frame (-25°, facing the open inlet) still found 90.

<img src="docs/inlet-detail.jpg" width="800" alt="Four crops: at 100 percent, a seam between two upper-row sky frames with almost no matches, invisible; at 100 percent, a seam in open water, invisible; the sky fill near the sun before the fix, with a dark cap meeting bright cloud along a curved contour; and after the fix, a gradual fade">

*Top: 1:1 crops centred on seams (orange ticks). Bottom: a defect this capture found.* The sky
fill above the top row was a flat colour, but near the low sun the cloud deck brightens steeply,
so the dark fill met bright cloud along a curved line. The fill now follows the photos' broad
brightness near the edge (blurred, so single clouds are not pulled into the dome), with a test
for it. The contour is mostly gone; a soft haze band remains where the photos stop.

**Reproduce it.** All 33 frames are in [`materials/dji-air3s-sphere`](materials/dji-air3s-sphere/),
downscaled to 1024 x 768 with GPS removed (3.8 MB). Stitching them takes 41 s here (median
0.50 px, one upper frame with few matches); CI does it on every push.

**Measured against a known answer.** A real capture has no ground truth. On a [synthetic benchmark](docs/derived-sets.md) cut from three CC0 drone spheres,
bundle adjustment brings a 2.61° gimbal error down to 0.014-0.015°, and on a
[rendered scene with drift and moving clouds](docs/synthetic-results.md) the drift model gets
0.027° against 0.119° for rotation only.

## Quickstart

Needs [uv](https://docs.astral.sh/uv/); dependencies are pinned in `uv.lock`.

```bash
gh repo clone nireson/sphere-pano-stitcher && cd sphere-pano-stitcher && uv sync
uv run sphere-pano stitch materials/dji-air3s-sphere -o stitched   # the real set, about 40 s
uv run sphere-pano view stitched/*_360_*.jpg
uv run sphere-pano demo           # synthetic shoot with known ground truth, about 25 s
```

For your own photos: `uv run sphere-pano stitch /path/to/DCIM` ([guide](docs/your-own-photos.md)).
GPS is left out of the output unless you pass `--keep-gps`. CI runs ruff, 93 tests, the synthetic
demo, the real set at 2048 px and the synthetic benchmark on one scene.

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
   error, each camera centre plus a ground plane. The gimbal angles stay in as a prior.
3. **Photometry.** Per-photo exposure, white balance and a shared vignetting curve, in linear light.
4. **Seams and blending.** Alpha-expansion graph cuts and Laplacian pyramids on a canvas that
   wraps at ±180°.
5. **Zenith fill and output.** A membrane fill with a sky prior that follows the photos'
   brightness near the edge, then GPano XMP written into the JPEG. The viewer is one
   dependency-free WebGL 2 file.

The cost function, references and synthetic figures are in [docs/algorithm.md](docs/algorithm.md);
performance, code layout and tests in [docs/engineering.md](docs/engineering.md).

## Where this breaks

* **Featureless sky.** Frames of even sky find almost no matches and are placed by the gimbal
  prior, good to a few degrees: invisible in a flat sky, not over a sharp cloud edge.
* **The zenith.** The top row reaches about 74° of elevation; above that the sky is a smooth
  filled dome that reads as haze, not cloud.
* **Water.** Waves move between shots. On glassy water with no shore in frame, expect the gimbal
  prior to take over.
* **Low-altitude parallax.** The drift model assumes flat ground; tall objects close to the drone
  can still double. I found none on the buildings or islands here.
* **Moving objects.** Graph-cut seams avoid most ghosts (2.1 % of the sky against 3.3 % for
  nearest-centre seams on the synthetic scene), but a boat crossing a seam can still be cut.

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

Code: MIT, copyright 2026 Nelson Ireson ([LICENSE](LICENSE)). The drone photographs in
`materials/dji-air3s-sphere` and the images made from them: © 2026 Nelson Ireson,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The synthetic benchmark's source
panoramas are CC0 1.0, by Daanvr on Wikimedia Commons, listed with hashes in
[SOURCES.md](SOURCES.md). Neither Wikimedia, that creator nor DJI is involved with or endorses
this project.
