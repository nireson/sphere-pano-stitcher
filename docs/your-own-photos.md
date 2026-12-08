# Stitching your own photo set

## What you need

The original JPEGs of a drone **sphere panorama**: the 20-30 individual frames the drone shoots,
not the stitched image it makes itself. On DJI drones these are in a folder like
`DCIM/PANORAMA/100_0001/` on the SD card (on some models they are mixed into `DCIM/100MEDIA/`;
that works too, because sets are found by capture time and direction).

Each frame must carry the drone's XMP metadata (`drone-dji:GimbalYawDegree`,
`GimbalPitchDegree`, `GimbalRollDegree`). Photos that went through an editor which strips XMP will
be skipped with the reason "no gimbal angles in XMP".

## Run it

```bash
# see which sets are in a folder
uv run sphere-pano scan /Volumes/SDCARD/DCIM

# stitch all of them (results go to ./output, which git ignores)
scripts/stitch-my-photos.sh /Volumes/SDCARD/DCIM

# or directly, with options
uv run sphere-pano stitch /Volumes/SDCARD/DCIM --out output --set 2 --width 8192 --ev 0.3
```

Useful options:

| Option | Effect |
|---|---|
| `--width 8192` | Output width. The default is the native resolution (about 17,000 px for a 12 MP drone), which needs a lot of memory and a few minutes. 8192 is much faster; see [engineering.md](engineering.md#performance) for measured times and memory. |
| `--set N` | Only stitch set N from `scan`. Repeatable. |
| `--balance 0..1` | How much to even out bright sky against dark ground (default 0.45). |
| `--ev 0.3` | Brighten (or darken, negative) the result, in stops. |
| `--keep-exposure` | Keep the photos' own brightness. By default the result is normalised to a mid-grey average and then lifted (by at most one stop) until the brightest clouds reach white. |
| `--north` | Put north in the middle of the image instead of the first photo's heading. |
| `--no-fill` | Leave the uncovered sky above the drone black instead of filling it. |
| `--no-parallax` | Use the pure-rotation model (skip drift correction). |
| `--debug` | Also write an overlay showing which photo each part of the panorama came from and where the seams run. |
| `--seams nearest`, `--blend feather` | Simpler seam and blend methods, for comparing against the defaults on your own set. |
| `--keep-gps` | Copy the first photo's GPS position into the output EXIF (off by default). |

Then look at it:

```bash
uv run sphere-pano view output/pano_..._360_8192x4096.jpg
```

The `*_360_*.jpg` file is tagged with the GPano XMP that Facebook, Google Photos, Kuula and other
360 viewers look for to display an upload as a sphere.

## Privacy

Drone photos record where they were taken to within a few metres, which is often someone's home.

* The stitched outputs do **not** include GPS unless you pass `--keep-gps`. The `*_report.json`
  next to them contains only alignment numbers and output file names (no folder paths).
* The `.gitignore` in this repo ignores all JPEG/PNG/DNG files outside `docs/` and `tests/data/`,
  plus `output/`, `stitched/`, `demo-output/`, `real-output/` and `materials/`, so photo sets are hard to commit by accident. Keep your photos
  outside the repo anyway.

## When it goes wrong

* **"Very few matching features"**: the frames are mostly water, haze or featureless sky. The
  gimbal angles are used as they are; expect visible seams.
* **A frame "has few matching features"**: usually a straight-down frame over water or a roof.
  Its placement leans on the gimbal angles. If the warning also says it "was moved" several degrees
  from them, the few matches may be wrong: check that part of the panorama with `--debug`.
* **A first stitch looks darker or brighter than the photos**: that is the automatic exposure.
  Use `--keep-exposure` to keep the photos' own brightness, or `--ev 0.3` to nudge it.
* **Doubled objects close to the drone**: parallax from wind drift is modelled for the ground,
  but not for tall things near the camera (masts, tree tops just below the drone).
* **"ignored: truncated JPEG"** in the scan: the file stops before the end of its image data,
  usually because a copy from the card was interrupted. Most decoders would still open it and fill
  the missing rows with grey, which would end up as a grey block in the panorama, so it is left
  out. Copy that frame from the card again.
* **A black wedge near the horizon**: frames are missing from that direction (dropped frames, an
  interrupted shoot). Gaps narrower than about 5° are filled from their surroundings; larger
  ones are left black on purpose and reported as a warning, because inventing a strip of landscape
  would be worse than showing the gap.
* Run with `--debug` and look at `*_seams.jpg` to see which photo supplied which region.
