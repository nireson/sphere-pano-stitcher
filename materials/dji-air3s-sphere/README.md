# Sample set: a real DJI sphere panorama, downscaled

33 frames of one sphere panorama shot by Nelson Ireson with a DJI Air 3S (camera FC9113) on
2026-12-11 at about 47 m above take-off, over a coastal inlet with islands. These are my own
photos, untouched apart from the two steps below.

- **Downscaled** from 4096 x 3072 to 1024 x 768 (Lanczos) and re-encoded as JPEG quality 85,
  3.8 MB in all.
- **GPS removed.** Only an allowlist of tags is copied back: camera model, capture time,
  exposure, focal length, and the DJI XMP gimbal and flight angles plus the height above take-off
  (`RelativeAltitude`). GPS (EXIF and `drone-dji` XMP), absolute altitude, serial numbers, maker
  notes and the thumbnail are not copied. `scripts/make_sample_set.py` made the set and fails if
  any GPS, latitude, longitude or serial-number tag survives.

Stitch it:

```bash
uv run sphere-pano stitch materials/dji-air3s-sphere -o stitched
```

On an Apple M4 Max this took 41 s: 4352 x 2176 output, median reprojection error 0.50 px
(RMS 0.83 px) at this size, horizon levelled by 0.85°, the sky within 16.3° of straight up filled.
One upper-row frame (PANO_0017) has few matches (22) and is placed mostly by its gimbal angles.
CI stitches this set at 2048 px wide on every push. Without GPS the drift prior falls back to
"no horizontal drift expected" (±2 m). In a scratch test with GPS put back into these same frames,
the solved drift moved from 0.61 m to 0.54 m and nothing else in the log changed beyond 0.01°.

## License

The photographs in this folder are © 2026 Nelson Ireson, licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
Credit: "Nelson Ireson". The code in this repository is MIT licensed (see [LICENSE](../../LICENSE)).
