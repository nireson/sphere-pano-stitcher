"""The derived-set path on real photography: a committed 2048 x 1024 copy of the CC0 Eyrieux drone
sphere (tests/data, see SOURCES.md), cut into a drone-style set, stitched and scored."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from spherepano import derive, real
from spherepano.geometry import angle_between, lonlat_to_dir, rot_from_ypr
from spherepano.metadata import read_photo, scan
from spherepano.pipeline import Options

FIXTURE = Path(__file__).parent / "data" / "eyrieux_2048x1024.jpg"
SETTINGS = derive.DeriveSettings(photo_width=400)


@pytest.fixture(scope="module")
def source() -> derive.Source:
    return derive.Source.load(str(FIXTURE), title="Drone sphere of Eyrieux 2023 - 1 of 3 (test copy)")


@pytest.fixture(scope="module")
def derived(source: derive.Source, tmp_path_factory: pytest.TempPathFactory):
    out = tmp_path_factory.mktemp("derived")
    shots, paths = derive.write_set(source, str(out), SETTINGS)
    return out, shots, paths


def test_fixture_is_small_and_has_no_metadata() -> None:
    data = FIXTURE.read_bytes()
    assert len(data) < 600_000
    # walk the marker segments up to the image data: only JFIF APP0 and the coding tables allowed
    pos, markers = 2, []
    while data[pos] == 0xFF and data[pos + 1] != 0xDA:
        markers.append(data[pos + 1])
        pos += 2 + int.from_bytes(data[pos + 2 : pos + 4], "big")
    assert not [m for m in markers if 0xE1 <= m <= 0xEF or m == 0xFE], [hex(m) for m in markers]  # no EXIF/XMP/COM


def test_xmp_and_exif_round_trip_on_derived_frames(derived) -> None:
    out, shots, paths = derived
    assert len(paths) == sum(c for _, c in derive.DJI_ROWS) == 25
    for shot, p in zip(shots, paths, strict=True):
        ph = read_photo(p)
        assert not hasattr(ph, "reason"), ph
        assert (ph.yaw, ph.pitch, ph.roll) == pytest.approx((shot.yaw, shot.pitch, shot.roll), abs=0.006)
        assert ph.focal35 == 24 and ph.lat is None and ph.lon is None  # Mini 3 Pro-like lens, no GPS
        assert ph.exposure_time == pytest.approx((1 / 800) * 2**shot.exposure_stops, rel=1e-3)
        assert ph.rel_alt == pytest.approx(SETTINGS.altitude_m, abs=0.5)
        xmp = Path(p).read_bytes()
        assert b"not a raw drone capture" in xmp  # every frame says what it is
    sets = scan([str(out)]).sets
    assert len(sets) == 1 and len(sets[0].photos) == 25


def test_gimbal_noise_and_exposure_are_realistic(derived) -> None:
    _, shots, _ = derived
    err = [math.degrees(angle_between(rot_from_ypr(s.yaw, s.pitch, s.roll), s.R_true)) for s in shots]
    assert 1.0 < float(np.median(err)) < 3.5
    stops = [s.exposure_stops for s in shots]
    assert float(np.median(stops)) == pytest.approx(0.0, abs=1e-9)
    assert max(stops) - min(stops) > 0.5


def test_derivation_is_deterministic(source: derive.Source, derived, tmp_path: Path) -> None:
    _, _, paths = derived
    _, again = derive.write_set(source, str(tmp_path), SETTINGS)
    assert Path(again[3]).read_bytes() == Path(paths[3]).read_bytes()


def test_frame_centre_samples_the_source_in_the_true_direction(source: derive.Source, derived) -> None:
    _, shots, paths = derived
    k = 9  # a frame in the -25 deg ring, looking at textured ground
    s = shots[k]
    img = cv2.imread(paths[k]).astype(np.float32)
    h, w = img.shape[:2]
    patch = img[h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4].mean((0, 1))
    d = s.R_true[:, 2]
    ref = source.sample_u8(d[None]).astype(np.float32)[0]
    # exposure, white balance and noise change the level a little; a wrong direction changes it a lot
    gain = 2 ** (s.exposure_stops / 2.2)
    assert np.abs(patch - ref * gain).max() < 30


def test_flat_ground_drift_moves_ground_not_sky() -> None:
    down = np.array([[0.0, 0.6, -0.8]])
    up = np.array([[0.0, 0.6, 0.8]])
    c = np.array([0.1, 0.0, 0.0])
    assert np.allclose(derive.flat_ground_dirs(up, c), up)
    g = derive.flat_ground_dirs(down, c)
    assert g[0, 0] > 0.05  # the ground point seen moves with the camera


def test_resampled_identity_and_score(source: derive.Source) -> None:
    eq = source.resampled(1024)
    lon, lat = 0.3, -0.4
    d = lonlat_to_dir(lon, lat)
    assert source.sample_u8(d[None])[0].astype(int) == pytest.approx(
        eq[int((math.pi / 2 - lat) / math.pi * 512), int((lon + math.pi) / (2 * math.pi) * 1024)].astype(int), abs=12
    )
    mask = np.ones(eq.shape[:2], bool)
    sc = real.score_pair(eq, eq, mask)
    assert sc["psnr_db"] == 99.0 and sc["ssim"] == pytest.approx(1.0)


def test_real_stitch_beats_gimbal_and_matches_source(source: derive.Source, derived, tmp_path: Path) -> None:
    out, shots, _ = derived
    photos = scan([str(out)]).sets[0].photos
    opt = Options(width=1024, seam_width=1024, center="north", tone_balance=0.0, auto_exposure=False, planet=False)
    row, res, acc = real._stitch_and_score(photos, shots, source, SETTINGS, str(tmp_path), opt, lambda _m: None)
    assert row["gimbal_median_deg"] > 1.0
    assert row["orientation_median_deg"] < 0.15  # ~20x better than the gimbal angles
    assert row["psnr_db"] > 28 and row["ssim"] > 0.9
    rows = real.per_photo(res, shots, acc.frame, SETTINGS, str(out))
    rings = real.ring_summary(rows)
    assert [r["gimbal_pitch_deg"] for r in rings] == [10.0, -25.0, -60.0, -90.0]
    # the upward ring is mostly clear sky: far more texture-free area than the ground rings
    assert rings[0]["median_low_texture_fraction"] > 3 * rings[1]["median_low_texture_fraction"]


def test_compare_results_tolerance() -> None:
    a = {"scenes": {"x": {"variants": {"full": {"orientation_median_deg": 0.03, "psnr_db": 33.0, "ssim": 0.95}}}}}
    b = json.loads(json.dumps(a))
    assert real.compare_results(a, b) == []
    b["scenes"]["x"]["variants"]["full"]["psnr_db"] = 34.0
    b["scenes"]["x"]["variants"]["full"]["seconds"] = 1.0  # timings are never compared
    probs = real.compare_results(a, b)
    assert len(probs) == 1 and "psnr_db" in probs[0]
