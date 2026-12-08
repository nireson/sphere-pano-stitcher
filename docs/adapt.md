# Adapting it for a team

How a team would run this on its own SD cards, what the photos must carry, and how to put the
result on a web page. The step-by-step commands and options are in
[your-own-photos.md](your-own-photos.md).

## Metadata the photos must have

| Field | Where | Required? | Used for |
|---|---|---|---|
| Gimbal yaw and pitch (`drone-dji:GimbalYawDegree`, `GimbalPitchDegree`) | XMP | **Yes** | The starting orientation of each frame and the guided matching. |
| Gimbal roll (`GimbalRollDegree`) | XMP | No (0 if missing) | Starting orientation. |
| Capture time | XMP `xmp:CreateDate` or EXIF | Recommended | Splitting a card into separate sets. |
| Relative altitude | XMP | Recommended | The drift model's ground-plane prior. |
| Focal length (`CalibratedFocalLength`, or EXIF 35 mm equivalent) | XMP / EXIF | Recommended | The starting focal length (a typical drone lens is assumed otherwise; the bundle adjustment refines it). |
| Exposure time, ISO, f-number | EXIF | Recommended | A prior for the per-photo exposure gains. |
| GPS | XMP | No | Set grouping only. Not written to the output unless you ask. |

All frames of one set must be the same size; a resized or re-exported frame starts a new set and
`scan` names it.

## When the gimbal angles are missing

Frames without gimbal yaw and pitch are **rejected at scan time** with "no gimbal angles in XMP".
There is no features-only fallback yet. The options are:

* Read the other manufacturer's tags. The parser lives in
  [`metadata.py`](../src/spherepano/metadata.py) (`read_photo`); everything downstream needs only a
  rough orientation per frame, within a few degrees. This is the usual adaptation.
* Write the tags yourself when the shooting pattern is known (for example a fixed ring pattern
  from a tripod head). [`derive.py`](../src/spherepano/derive.py) shows how this repo writes
  `drone-dji` gimbal XMP into frames.
* Photos that went through an editor which strips XMP have to be re-exported from the originals.

## Privacy defaults

* Outputs carry **no GPS** unless you pass `--keep-gps`. The stitched JPEG keeps only GPano tags
  and basic EXIF written by the pipeline.
* The `*_report.json` next to each output holds alignment numbers and file names, no folder paths.
* `sphere-pano view` serves only the panorama you name, never the folder around it.
* The repo's `.gitignore` ignores JPEG, PNG and DNG files outside `docs/` and `tests/data/`, plus
  the output folders, so photo sets are hard to commit by accident.

## Batch processing

`sphere-pano scan /Volumes/SDCARD/DCIM` lists every set it finds on a card;
`sphere-pano stitch /Volumes/SDCARD/DCIM --out output --width 8192` stitches all of them.
[`scripts/stitch-my-photos.sh`](../scripts/stitch-my-photos.sh) wraps that for a whole card.

## Putting a result on a web page

The viewer is one static HTML file with no dependencies that loads the image named in `?src=`.
Copy [`src/spherepano/viewer/index.html`](../src/spherepano/viewer/index.html) next to the
panorama on any static host (GitHub Pages, S3, a plain web server) and embed it:

```html
<iframe src="/tour/index.html?src=pano_8192x4096.jpg"
        width="100%" height="480" style="border:0" allowfullscreen
        title="360° view of the site"></iframe>
```

The viewer loads the whole image as one texture and downsizes anything wider than the GPU's limit
(often 16,384 px), so use the `*_preview.jpg` for sharing on the web.

## Want this for your team?

I can adapt it to another drone's metadata, brand the viewer, or set up batch processing for a
survey or real-estate team. See [Tidemill](https://tidemillworks.com).
