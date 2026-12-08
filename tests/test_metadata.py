from pathlib import Path

import numpy as np
import pytest

from spherepano import metadata, output, synthetic
from spherepano.metadata import Photo, group_sets, read_photo, scan


def test_reads_gimbal_angles_and_exif(shoot) -> None:
    _, shots, paths = shoot
    p = read_photo(paths[3])
    assert isinstance(p, Photo)
    assert (p.width, p.height) == (400, 300)
    assert p.yaw == pytest.approx(shots[3].yaw, abs=0.01)
    assert p.pitch == pytest.approx(shots[3].pitch, abs=0.01)
    assert p.rel_alt == pytest.approx(50.0)
    assert p.time_str == "2026-01-01 12:00:06"
    assert p.exposure_value is not None
    assert p.model == "Synthetic Camera"
    # focal length from the 35 mm equivalent is within a couple of percent of the truth
    true_f = 200 / np.tan(np.radians(36))
    assert metadata.default_focal_px(p) == pytest.approx(true_f, rel=0.03)


def test_scan_finds_one_complete_set(shoot) -> None:
    _, shots, paths = shoot
    r = scan([str(Path(paths[0]).parent)])
    assert len(r.sets) == 1 and not r.small and not r.rejected
    s = r.sets[0]
    assert len(s.photos) == len(shots)
    assert s.complete and s.coverage > 0.6


def test_rejects_stitched_panoramas_and_plain_jpegs(tmp_path: Path) -> None:
    img = np.zeros((32, 64, 3), np.uint8)
    pano = tmp_path / "pano.jpg"
    output.save_equirect(str(pano), img, 0.0, [])
    plain = tmp_path / "plain.jpg"
    plain.write_bytes(output.encode_jpeg(img))
    (tmp_path / "notes.txt").write_text("hi")
    assert read_photo(str(pano)).reason == "already a stitched panorama"  # type: ignore[union-attr]
    assert read_photo(str(plain)).reason == "no gimbal angles in XMP"  # type: ignore[union-attr]
    assert metadata.find_images([str(tmp_path)]) == [str(tmp_path / "pano.jpg"), str(tmp_path / "plain.jpg")]


def test_truncated_jpeg_is_rejected(shoot, tmp_path: Path) -> None:
    """An interrupted card copy (head -c) must not be stitched as a grey block."""
    _, _, paths = shoot
    data = Path(paths[5]).read_bytes()
    cut = tmp_path / "cut.JPG"
    cut.write_bytes(data[: len(data) // 2])
    assert metadata.jpeg_is_complete(paths[5])
    assert not metadata.jpeg_is_complete(str(cut))
    assert read_photo(str(cut)).reason.startswith("truncated JPEG")  # type: ignore[union-attr]
    # a trailing byte or two after EOI (some cameras pad) is still complete
    padded = tmp_path / "padded.JPG"
    padded.write_bytes(data + b"\x00\x00")
    assert isinstance(read_photo(str(padded)), Photo)


def test_xmp_parsing_handles_both_forms_and_the_longitude_typo() -> None:
    xmp = '<drone-dji:GimbalYawDegree>-100.80</drone-dji:GimbalYawDegree> drone-dji:GpsLongtitude="+12.5"'
    assert metadata._xmp_value(xmp, "GimbalYawDegree") == "-100.80"
    assert metadata._xmp_value(xmp, "GpsLongtitude") == "+12.5"


def _photo(name: str, t: float, yaw: float, pitch: float = 0.0) -> Photo:
    return Photo(path=f"/x/{name}", name=name, width=400, height=300, yaw=yaw, pitch=pitch, roll=0.0, time=t)


def test_grouping_splits_on_time_gaps_and_repeated_directions() -> None:
    first = [_photo(f"A{i}", 2.0 * i, -180 + 45 * i) for i in range(8)]
    # same directions again right after: a second panorama, even without a time gap
    second = [_photo(f"B{i}", 16.0 + 2.0 * i, -180 + 45 * i) for i in range(8)]
    # much later, a short burst in one direction
    burst = [_photo(f"C{i}", 500.0 + i, 10.0) for i in range(3)]
    good, small = group_sets(first + second + burst)
    assert [len(s.photos) for s in good] == [8, 8]
    assert len(small) == 1 and len(small[0].photos) == 3


def test_sphere_coverage_of_the_synthetic_pattern() -> None:
    shots = synthetic.plan_shots()
    photos = [_photo(str(i), float(i), s.yaw, s.pitch) for i, s in enumerate(shots)]
    for p in photos:
        p.focal35 = 26.0
    cov = metadata.sphere_coverage(photos)
    assert 0.65 < cov < 0.95  # everything except the sky above the top row


def test_a_size_change_is_named_as_the_reason_for_a_split() -> None:
    """Re-exported frames at another size can't join the set; scan says so rather than only
    reporting a too-small group."""
    from dataclasses import replace

    photos = [_photo(f"P{i}", 2.0 * i, -180 + 30 * i, pitch=-20 if i % 2 else 20) for i in range(12)]
    photos[:3] = [replace(p, width=200, height=150) for p in photos[:3]]
    good, small = group_sets(photos)
    assert [len(s.photos) for s in good] == [9] and len(small) == 1
    msg = " ".join(small[0].warnings)
    assert "200x150" in msg and "400x300" in msg and "resized or re-exported" in msg
    assert any("200x150" in w for w in good[0].warnings)
