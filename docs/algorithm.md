# How sphere-pano-stitcher works

The full write-up of the pipeline. The [README](../README.md) has the real drone capture and the
short version; [synthetic-results.md](synthetic-results.md) has the ground-truth ablations. Every
figure on this page comes from the synthetic demo shoot (`scripts/make_demo.sh`); the
real-material figures are listed in [derived-sets.md](derived-sets.md).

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

## Pipeline stages

### 1. Metadata and grouping

*Code: [`metadata.py`](../src/spherepano/metadata.py).*

Every frame's gimbal yaw/pitch/roll gives a starting orientation
good to a few degrees. Mixed folders are split into panorama sets by capture time, GPS distance,
altitude and repeated directions. Duplicate frames (the same set copied twice) are dropped. A
change of image size also starts a new set, and scan says which photos differ, because a resized
or re-exported frame can't share the set's intrinsics.

### 2. Features and matching

*Code: [`features.py`](../src/spherepano/features.py).*

SIFT on a
contrast-equalised image, converted to RootSIFT. Only pairs whose prior orientations overlap are
matched, with exact brute-force nearest neighbours. At these descriptor counts that is as fast as
FLANN, and unlike FLANN's randomised trees it gives the same matches on every run, so the demo
numbers reproduce exactly. A match must pass Lowe's ratio test, land near where the gimbal prior
predicts, and agree on a homography under MAGSAC++ (seeded, for the same reason).

![Inlier matches between two neighbouring frames](matches.jpg)

### 3. Bundle adjustment

*Code: [`bundle.py`](../src/spherepano/bundle.py), [`align.py`](../src/spherepano/align.py).*

A Levenberg-Marquardt solver written from scratch on NumPy, with analytic Jacobians (checked
against finite differences in the tests). The unknowns are a rotation per photo, parameterised on
SO(3) as $`R_k = \exp([\omega_k]_\times)\,R_k^{0}`$ around the gimbal reading, a shared focal length,
two radial distortion terms and, optionally, each photo's camera centre $`c_k`$ plus the distance
$`H`$ to a ground plane. It minimises

```math
E = \sum_{\text{matches}} \rho\big(\lVert f_0\,(\hat u_{ab} - d_b)\rVert^2\big)
  + \sum_k \lVert \omega_k \rVert^2_{\Sigma_\omega}
  + \sum_k \lVert c_k - \bar c_k \rVert^2_{\Sigma_c},
\qquad \rho(s) = \sigma^2 \log\!\left(1 + s/\sigma^2\right)
```

where $`d_b`$ is the measured ray of the match in photo $`b`$, and $`\hat u_{ab}`$ is the ray from photo
$`a`$ intersected with the scene model and seen again from $`b`$'s centre. The scene model puts the
ground on the plane and the sky at infinity. The Cauchy loss $`\rho`$ is handled with IRLS weights.
The priors keep rotations near the gimbal (tighter in tilt than in yaw) and centres near the
GPS/barometer track. A drone hovering in wind drifts 0.2-0.6 m between shots. That shows up as
parallax on the ground, which rotations alone cannot explain. The solve runs in three stages:
rotation only, then rotation vs. drift model chosen by error, then prune outliers and polish. At
the end it re-levels the horizon against the average gimbal tilt. Sky matches between frames taken
more than a few seconds apart are dropped first, because clouds move.

![Orientation error per photo: gimbal angles around 0.5-5 degrees, solved orientations around 0.01-0.06 degrees](orientation-error.svg)

### 4. Photometric model

*Code: [`photometric.py`](../src/spherepano/photometric.py).*

Drones auto-expose
every frame, sometimes stops apart. A linear least-squares fit with a Cauchy loss over the overlaps solves
per-photo exposure, per-channel white balance and a shared radial vignetting curve in linear light,
with the EXIF exposure as a prior.

### 5. Seams

*Code: [`seams.py`](../src/spherepano/seams.py).*

Alpha-expansion graph cuts (PyMaxflow) on a
periodic equirect grid. The data term prefers photo centres and avoids blown highlights and crushed
shadows. The smoothness term is the colour disagreement across the cut, weighted by the true edge
length on the sphere. The seams end up where the photos agree. `--debug` writes this overlay, one
tint per source photo:

![Graph-cut seams: each photo's region tinted a different colour, seams in white](seams.jpg)

The untinted sky at the top is the zenith fill, not a photo. The wide band along the bottom is the
single straight-down photo.

### 6. Blending

*Code: [`blend.py`](../src/spherepano/blend.py).*

Laplacian-pyramid blending in log
radiance on a canvas that wraps at ±180°, so there is no line where the image's left and right
edges meet.

### What seams and blending buy

On the standard demo shoot the alignment is good to a few hundredths of a degree and the scene
holds still, so the compositing barely matters. `demo --compare` stitches the same alignment three
ways and the ground PSNR is within half a decibel for all of them (see the table in [synthetic-results.md](synthetic-results.md)).
The feather blend even scores slightly higher, because averaging several photos cancels some of
their noise.

Seams earn their keep when the photos disagree, which in a real shoot means things that move. A
drone takes 1-2 minutes for a sphere set, and clouds a couple of kilometres away cross several
degrees of sky in that time. `make_figures.py` renders the same shoot with the clouds drifting
8° from the first frame to the last and composites one alignment three ways.

Scoring moving clouds needs care, because there is no single right answer: each photo saw the sky
at its own moment. So the truth is rendered at all 23 moments, and every 17-pixel (3°) patch of
composited sky keeps its best match among them
([`evaluate.moment_error`](../src/spherepano/evaluate.py)). A patch taken whole from one photo
matches that photo's moment. A ghost matches none. Judging patches rather than single pixels
matters: per pixel, a doubled edge can match one moment here and another next door, and the
three composites came out indistinguishable. Over the photographed sky (4° to 40° elevation), the
share of patches more than 8 levels from every moment is:

| Compositing | Ghosted sky | Mean distance to nearest moment |
|---|---|---|
| Feather blend | 2.7 % | 4.90 levels |
| Multi-band, nearest-centre seams | 3.3 % | 4.94 levels |
| Graph-cut seams + multi-band | 2.1 % | 4.82 levels |

![Moving clouds composited three ways, each with its error map against the nearest moment](blend-ablation.jpg)

* **Feather blend** (every photo averaged in, weighted by distance from its edge): each cloud edge
  is a blend of two positions, a soft smear rather than a sharp double.
* **Multi-band along nearest-centre seams**: the seam runs straight through moving clouds, and
  the blend's low-frequency bands mix the two cloud positions along it, leaving a doubled outline.
  This is the worst of the three.
* **Graph-cut seams + multi-band** (the default): the cut prefers places where the photos agree,
  which for moving clouds is mostly open sky, so most clouds come from one photo.

The margin is modest because the synthetic clouds are soft-edged blobs, so even a doubled cloud is
a faint error. I'd expect a larger gap for crisp moving objects, but I haven't measured it.

### 7. Hole fill

*Code: [`fill.py`](../src/spherepano/fill.py).*

The sky above the top row is reprojected
into a pole-centred (azimuthal equidistant) image. Filling there instead of in equirect space
avoids the radial streaks every equirect method draws towards the pole. The fill does not continue
the raw boundary. An earlier version did, and every cloud touching the coverage edge was pulled up
into the dome as a soft white plume. Instead it builds a sky prior:

* In each 5° azimuth bin, take the trusted pixels in the last 8° below the coverage edge and keep
  only the darkest 30 %. Under broken cloud that is the clear sky. Under even overcast it is still
  the cloud deck, so overcast skies stay overcast. A bin that is still well above the running
  median of the bins within ±60° (heavy cloud right at the edge) is re-estimated from its
  neighbours, so it can't paint a pale wedge into the dome. The comparison used to be with the
  median of the whole circle, which also threw out the broad glow on the sun's side of an overcast
  sky and left a dark cap there (found on the real coastal capture).
* Smooth those colours around the circle (20° Gaussian). Azimuths that no photo reaches, on a
  partial set, are interpolated around the circle, never taken as black.
* Fit how the clear sky changes with elevation across 1° rings of the band. It usually deepens
  towards the zenith. Continue that trend into the hole, levelling off over 15° and clamped so it
  can't run away.

A coarse-to-fine harmonic (membrane) interpolation of the prior fills the hole. Near the edge the
fill then follows the photos' broad brightness (`photo_trend`): the photo-minus-fill residual,
blurred over 3° so no single cloud survives and held within 0.3 (log radiance) of the clear-sky
residual around that azimuth, continued a few degrees into the hole. Without it, a steep real
gradient near the edge (an overcast deck brightening towards a low sun) was flattened by the
feather and released at its end as a soft contour across the clouds. The real photo
pixels come back through a 10° feather inside the coverage edge. A feather that depends only on
the distance from the edge draws that edge as one straight line through every cloud (a hard
circle in the little-planet view), so the fade front is made irregular: a fixed-seed smooth noise
field with features about 4° across shifts it back and forth, and cloud is faded a little earlier
than clear sky. Mixing is linear in radiance, which is how thin cloud actually looks; mixing in
log radiance turned half-faded cloud grey. The irregularity is scaled by $d(1-d)$, where $d$ is
the depth into the feather, so it vanishes at both ends and never leaves a step. The photos are
trusted from 0.6° inside their edge, where the outermost pixels are least reliable.

The wider feather costs about 0.2 dB of PSNR on the photographed area (34.0 to 33.8 dB), because
the bottom of the fade reaches below the 40° line the score uses. I think that is the right trade:
the old fade was more faithful pixel for pixel and looked like a lid on the sky.

When only some upper-row photos are missing (skipped or blurred shots), the hole reaches down to
the top of the row below in those directions. The fill then measures how far the hole runs from the
pole in each column and widens its working cap to take in the whole hole plus the feather. Before
that, the rim of the cap cut the lower row's clouds along a straight line. The feather follows a
distance transform of the actual coverage, so the side edges of the remaining upper photos fade
too, and `stitch` warns that the upper row is incomplete.

![Looking straight up: the hole the photos leave, the default fill, and the fill with five of the eight upper photos removed](fill.jpg)

A sector missing from a partial set (an interrupted shoot or dropped frames) is not invented. A
hole that covers less than half of its rows doesn't count as part of the polar cap. If it is larger
than 3 % of the image it is left black, and `stitch` says so in the terminal and in the report.

### 8. Output

*Code: [`output.py`](../src/spherepano/output.py), [`pipeline.py`](../src/spherepano/pipeline.py).*

Edge-aware sky/ground tone balance (a self-guided filter on log luminance, so the sky can be
pulled down against the ground without halos), auto exposure to a mid-grey key, a soft highlight
shoulder and dithered 8-bit quantisation. A mid-grey key on its own made a bright clear-sky
scene dull, with white clouds landing at about 175 of 255, so after the key the exposure is lifted,
by at most one stop, until the 99.5th percentile of luminance reaches the shoulder. Scenes whose
highlights already get there are left alone. `--keep-exposure` skips all of this and keeps the
photos' own exposure. GPano XMP and EXIF are then written straight
into the JPEG segments. (The demo turns the tone balance and auto exposure off, so its output can
be compared with the truth pixel for pixel.)

### The viewer

*Code: [`viewer/index.html`](../src/spherepano/viewer/index.html).*

The viewer is one static HTML file
using plain WebGL 2. A single fragment shader casts a ray per pixel. Its projection blends
continuously from rectilinear to stereographic, as a general perspective projection with the eye
sliding back from the sphere's centre to its surface, so the little-planet swoop is one animated
parameter. The local server exposes only the requested panorama, never the folder around it.

![The viewer's interface](viewer.jpg)

## References

The textbook parts, and where they come from:

* M. Brown and D. G. Lowe, "Automatic panoramic image stitching using invariant features," *IJCV*
  74(1), 2007. The overall recipe: features, pairwise matching, rotation-only bundle adjustment,
  gain compensation, multi-band blending.
* B. Triggs, P. McLauchlan, R. Hartley and A. Fitzgibbon, "Bundle adjustment: a modern synthesis,"
  *Vision Algorithms: Theory and Practice*, 2000. Levenberg-Marquardt, robust losses, gauge freedom.
* D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *IJCV* 60(2), 2004.
  SIFT and the ratio test.
* R. Arandjelović and A. Zisserman, "Three things everyone should know to improve object
  retrieval," *CVPR* 2012. RootSIFT.
* D. Barath, J. Noskova, M. Ivashechkin and J. Matas, "MAGSAC++, a fast, reliable and accurate
  robust estimator," *CVPR* 2020.
* Y. Boykov, O. Veksler and R. Zabih, "Fast approximate energy minimization via graph cuts,"
  *IEEE TPAMI* 23(11), 2001. Alpha-expansion.
* V. Kwatra, A. Schödl, I. Essa, G. Turk and A. Bobick, "Graphcut textures: image and video
  synthesis using graph cuts," *SIGGRAPH* 2003. Seams as minimum cuts over colour disagreement.
* P. J. Burt and E. H. Adelson, "A multiresolution spline with application to image mosaics,"
  *ACM TOG* 2(4), 1983. Laplacian-pyramid blending.
* P. Pérez, M. Gangnet and A. Blake, "Poisson image editing," *SIGGRAPH* 2003. Membrane
  interpolation of a missing region from its boundary.
* K. He, J. Sun and X. Tang, "Guided image filtering," *ECCV* 2010. The edge-aware filter in the
  tone balance.

What I think is new here is the combination, not any single piece. Solving camera position
against a plane is not new in itself: Hugin's optimiser has per-image translation (TrX/TrY/TrZ)
and a plane orientation for mosaic work, set up by hand. What this pipeline adds is choosing
between the drift model and a pure-rotation model automatically from the reprojection error,
holding the camera centres to the drone's barometer/GPS track as a prior, using the gimbal readings
as the starting point, a prior and a guide for matching, the cloud-rejecting sky prior the zenith
membrane is solved from with the irregular feather into it, and scoring every stitch against a
rendered ground truth in the solution's own frame. Brown and Lowe's model is rotation-only, which
is the "camera spinning in place" assumption a drifting drone breaks.

