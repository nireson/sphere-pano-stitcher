# Sources

Everything in this repo that comes from outside it, where it came from, and what it is used for.
The headline material is my own drone capture; the CC0 panoramas below feed the synthetic benchmark.

## Real capture: my own DJI sphere (committed, downscaled)

| Key | What | Creator | Licence | Used for |
|---|---|---|---|---|
| `dji-air3s-sphere` | 33 frames of one sphere panorama, DJI Air 3S (camera FC9113), shot 2026-12-11 at about 47 m above take-off over a coastal inlet with islands | Nelson Ireson (own work) | CC BY 4.0, credit "Nelson Ireson" | The headline result: README figures, terminal capture, default panorama of the live demo, CI stitch. |

The originals (4096 x 3072, with GPS) stay out of git. `materials/dji-air3s-sphere/` holds all 33
frames downscaled to 1024 x 768 (JPEG q85, 3.8 MB) by `scripts/make_sample_set.py`, which copies
back only an allowlist of tags (camera, time, exposure, focal length, DJI gimbal and flight angles,
height above take-off) and refuses to finish if any GPS, latitude, longitude or serial-number tag
survives. The place is visible in the pictures; its coordinates are in no committed file.

Files made from it:

| File | What it is |
|---|---|
| `docs/inlet-360.jpg` | This pipeline's native-resolution stitch (17408 x 8704) of the original frames, downscaled to 2560 x 1280 by Pillow. No EXIF or XMP. |
| `docs/inlet-planet.jpg` | The little planet from the same run, 1200 x 1200. |
| `docs/inlet-detail.jpg` | 1:1 crops of two seams, and the zenith fill before and after the fix in `fill.photo_trend`. |
| `docs/cli-stitch.png` | Terminal capture of that run (`scripts/render_terminal.py`, text exactly as printed). |
| `docs/demo/inlet-360.jpg` | The same stitch at 6144 x 3072 (JPEG q82) for the live demo, written by `scripts/make_pages_demo.py --inlet`. No EXIF or XMP. |

## Source panoramas (not committed)

Three CC0 drone spheres from Wikimedia Commons. All three are own work by the Commons user
Daanvr, shot with a DJI Mini 3 Pro (camera FC3582) and stitched on the drone by DJI's software.
I checked the licence of each on its Commons file page on 2026-12-08: "This file is made available
under the Creative Commons CC0 1.0 Universal Public Domain Dedication". CC0 does not require
credit, but I credit the creator anyway. Neither Wikimedia nor the creator nor DJI is involved with
or endorses this project.

The originals are 7.5-10 MB each and stay out of git. `uv run sphere-pano fetch` (or
`python scripts/fetch_materials.py`) downloads them from the URLs below and refuses any file whose
SHA-1 or SHA-256 differs. The manifest it uses is `src/spherepano/materials.py`, and
`tests/test_materials.py` fails if this file and that manifest disagree.

| Key | Title | Creator | Licence | Retrieved | Used for |
|---|---|---|---|---|---|
| `eyrieux` | Drone sphere of Eyrieux 2023 - 1 of 3 (8192 x 4096, captured 2023-09-08) | Daanvr (own work) | CC0 1.0 | 2026-12-08 | Main scene: river valley, fields and a village. Derived set, stitch, scores, ablations, parallax test, test fixture. |
| `crotte` | Drone sphere Vallée de la Crotte 2023 - 6 of 7 (8192 x 4096, captured 2023-08-28) | Daanvr (own work) | CC0 1.0 | 2026-12-08 | Second scene: forested gorge under cumulus cloud. Derived set, stitch, scores, ablations. |
| `lac-grand-desert` | Drone sphere Lac Grand Desert 2023 (8192 x 4096, captured 2023-09-06) | Daanvr (own work) | CC0 1.0 | 2026-12-08 | Limits scene: glacial lake, bare rock, snow and clear sky. Derived set, stitch, scores, ablations. |

URLs and hashes (identical to the fetch manifest):

- `eyrieux`
  - file page: https://commons.wikimedia.org/wiki/File:Drone_sphere_of_Eyrieux_2023_-_1_of_3.jpg
  - download: https://upload.wikimedia.org/wikipedia/commons/3/3d/Drone_sphere_of_Eyrieux_2023_-_1_of_3.jpg
  - SHA-1 `7736fe2946cf9e2b6feaf53814fa1cb0e00bc932`
  - SHA-256 `16d9f16213f38658a7af1f2012efd9055ad7fbbe0604667976e1cf7970456b3b`
- `crotte`
  - file page: https://commons.wikimedia.org/wiki/File:Drone_sphere_Vall%C3%A9e_de_la_Crotte_2023_-_6_of_7.jpg
  - download: https://upload.wikimedia.org/wikipedia/commons/b/b4/Drone_sphere_Vall%C3%A9e_de_la_Crotte_2023_-_6_of_7.jpg
  - SHA-1 `17abb59f1e1f5ecd6a7c65b69c52bfad83c0663d`
  - SHA-256 `be96a24d78313f09d906d9654f9ddd5294d741b93d7f8f5091bf71dfa1454609`
- `lac-grand-desert`
  - file page: https://commons.wikimedia.org/wiki/File:Drone_sphere_Lac_Grand_Desert_2023.jpg
  - download: https://upload.wikimedia.org/wikipedia/commons/0/0f/Drone_sphere_Lac_Grand_Desert_2023.jpg
  - SHA-1 `d1c80aff31069d9e90f795b6d74443274ee87241`
  - SHA-256 `4db56b6ef871f6e0ab88b7c6ff05edac4e05e2a3d2088dd71524aeaf1badca34`

The Commons originals carry the drone's GPS position in their EXIF. That position is public on
Commons, but nothing committed here keeps it (see below).

## How the derived material is made

These panoramas are already stitched. No public-domain or CC0 set of *raw* drone sphere frames
with DJI gimbal metadata could be found, so `sphere-pano real` and `sphere-pano derive` **cut a
drone-style shot set out of each panorama**. The frames are real photography, but they are cut
from a stitched panorama and are **not a raw drone capture**. The gimbal noise, per-shot
exposure, lens distortion and vignetting are simulated, and any drift between shots is a
flat-ground approximation. Details: [docs/derived-sets.md](docs/derived-sets.md).

## Derived files committed to this repo

| File | Derived from | What it is |
|---|---|---|
| `tests/data/eyrieux_2048x1024.jpg` | `eyrieux` | Downscaled to 2048 x 1024 and re-encoded by OpenCV (JPEG q88). Test fixture. No EXIF, XMP, GPS or JPEG comment. |
| `docs/real-results.json` | all three | Numbers written by `uv run sphere-pano real --compare --parallax-test --results docs/real-results.json`. |
| `docs/eyrieux-360.jpg`, `docs/crotte-360.jpg`, `docs/lac-grand-desert-360.jpg` | that scene | This pipeline's stitch of the scene's derived set (4096 x 2048 for Eyrieux, 2048 x 1024 for the others), re-encoded by OpenCV with no metadata at all. |
| `docs/eyrieux-viewer.webp`, `docs/eyrieux-viewer.jpg`, `docs/eyrieux-phone.jpg` | `eyrieux` | Screen recordings of this repo's WebGL viewer showing `docs/eyrieux-360.jpg` (desktop and 390 px phone width). |
| `docs/real-planets.jpg` | all three | Little-planet renders of the three stitches. |
| `docs/real-matches.jpg`, `docs/real-limits.jpg` | `eyrieux`, `lac-grand-desert` | Derived frames with feature matches or inlier points drawn on them. |
| `docs/eyrieux-alignment.jpg`, `docs/eyrieux-exposure.jpg`, `docs/eyrieux-parallax.jpg`, `docs/eyrieux-zenith.jpg`, `docs/lac-grand-desert-fold.jpg` | that scene | Crops of stitches and of the source panorama resampled into the stitch's frame, with error or brightness maps. |
| `docs/eyrieux-opencv.jpg` | `eyrieux` | OpenCV's `cv2.Stitcher` output on the Eyrieux derived frames, next to this pipeline's stitch. |
| `docs/demo/panos.js` | `eyrieux` | This pipeline's stitch of the Eyrieux derived set, re-compressed as a base64 JPEG (3072 px wide) for the demo page's secondary panorama. Written by `scripts/make_pages_demo.py`; no EXIF, GPS or comment metadata. |
| `docs/real-orientation.svg` | all three | Chart drawn from `docs/real-results.json`; contains no image data. |

All of the above are written by `scripts/make_real_demo.sh` (which runs `sphere-pano fetch`,
`sphere-pano real`, `scripts/make_real_figures.py` and `scripts/make_demo.py`). The JPEGs are
encoded by OpenCV, ffmpeg or Pillow from pixel data only, so none carries EXIF, XMP or GPS.

Derived frames written by `derive` carry DJI-style gimbal XMP made by this repo, plus an XMP
`dc:description` and EXIF `ImageDescription` saying they were cut from a stitched panorama. They
have no GPS. The source's own EXIF and XMP are never copied.

## Not used

Two CC0 aerial panoramas from the "3D Südtirol" collection on Commons (AirPustertal 28,
AirVinschgau 15) and three CC0 Poly Haven HDRIs were reviewed and are not used. If the Südtirol
items are ever added: their Commons pages say the images were donated by Stiftung Südtiroler
Sparkasse and show no VRT (permission ticket).

All synthetic images in `docs/` (`synthetic-*`, the demo animation of the synthetic scene and the
synthetic figures) are rendered by this repo and have no outside source.
