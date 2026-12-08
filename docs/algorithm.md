# How sphere-pano-stitcher works

The full write-up of the pipeline. The [README](../README.md) has the results and the short
version. Every figure here comes from the synthetic demo shoot (`scripts/make_demo.sh`).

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

**1. Metadata and grouping.** Every frame's gimbal yaw/pitch/roll gives a starting orientation
good to a few degrees. Mixed folders are split into panorama sets by capture time, GPS distance,
altitude and repeated directions. Duplicate frames (the same set copied twice) are dropped.

**2. Features and matching** ([`features.py`](../src/spherepano/features.py)). SIFT on a
contrast-equalised image, converted to RootSIFT. Only pairs whose prior orientations overlap are
matched, with exact brute-force nearest neighbours. At these descriptor counts that is as fast as
FLANN, and unlike FLANN's randomised trees it gives the same matches on every run, so the demo
numbers reproduce exactly. A match must pass Lowe's ratio test, land near where the gimbal prior
predicts, and agree on a homography under MAGSAC++ (seeded, for the same reason).

![Inlier matches between two neighbouring frames](matches.jpg)

**3. Bundle adjustment** ([`bundle.py`](../src/spherepano/bundle.py), [`align.py`](../src/spherepano/align.py)).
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

![Orientation error per photo: gimbal angles around 0.5-5 degrees, solved orientations around 0.01-0.06 degrees](orientation-error.svg)

**4. Photometric model** ([`photometric.py`](../src/spherepano/photometric.py)). Drones auto-expose
every frame, sometimes stops apart. A robust linear least-squares fit over the overlaps solves
per-photo exposure, per-channel white balance and a shared radial vignetting curve in linear light,
with the EXIF exposure as a prior.

**5. Seams** ([`seams.py`](../src/spherepano/seams.py)). Alpha-expansion graph cuts (PyMaxflow) on a
periodic equirect grid. The data term prefers photo centres and avoids blown highlights and crushed
shadows. The smoothness term is the colour disagreement across the cut, weighted by the true edge
length on the sphere. The seams end up where the photos agree. `--debug` writes this overlay, one
tint per source photo:

![Graph-cut seams: each photo's region tinted a different colour, seams in white](seams.jpg)

**6. Blending** ([`blend.py`](../src/spherepano/blend.py)). Laplacian-pyramid blending in log
radiance on a canvas that wraps at ±180°, so there is no line where the image's left and right
edges meet.

**7. Hole fill** ([`fill.py`](../src/spherepano/fill.py)). The sky above the top row is reprojected
into a pole-centred (azimuthal equidistant) image. Filling there instead of in equirect space
avoids the radial streaks every equirect method draws towards the pole. The fill does not continue
the raw boundary. An earlier version did, and every cloud touching the coverage edge was pulled up
into the dome as a soft white plume. Instead it builds a sky prior:

* In each 5° azimuth bin, take the trusted pixels in the last 8° below the coverage edge and keep
  only the darkest 30 %. Under broken cloud that is the clear sky. Under even overcast it is still
  the cloud deck, so overcast skies stay overcast.
* Smooth those colours around the circle (20° Gaussian). Azimuths that no photo reaches, on a
  partial set, are interpolated around the circle, never taken as black.
* Fit how the clear sky changes with elevation across 1° rings of the band. It usually deepens
  towards the zenith. Continue that trend into the hole, levelling off over 15° and clamped so it
  can't run away.

A coarse-to-fine harmonic (membrane) interpolation of the prior fills the hole. The real photo
pixels come back through a 5° feather inside the coverage edge, so a cloud at the edge fades into
the sky instead of streaking upward. The photos are trusted from 0.6° inside their edge, where
the outermost pixels are least reliable.

A sector missing from a partial set (an interrupted shoot or dropped frames) is not invented. A
hole that covers less than half of its rows doesn't count as part of the polar cap. If it is larger
than 3 % of the image it is left black, and `stitch` says so in the terminal and in the report.

**8. Output** ([`output.py`](../src/spherepano/output.py)). Edge-aware sky/ground tone balance, a soft
highlight shoulder and dithered 8-bit quantisation. GPano XMP and EXIF are then written straight
into the JPEG segments. (The demo turns the tone balance and auto exposure off, so its output can
be compared with the truth pixel for pixel.)

**The viewer** ([`viewer/index.html`](../src/spherepano/viewer/index.html)) is one static HTML file
using plain WebGL 2. A single fragment shader casts a ray per pixel. Its projection blends
continuously from rectilinear to stereographic, as a general perspective projection with the eye
sliding back from the sphere's centre to its surface, so the little-planet swoop is one animated
parameter. The local server exposes only the requested panorama, never the folder around it.

![The viewer's interface](viewer.jpg)
